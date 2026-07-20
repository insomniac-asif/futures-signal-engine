"""Exhaustion Reversal setup detector.

Detection logic:
1. Calculate how far price has moved from session VWAP (or session open as fallback).
2. If the move exceeds a configurable ATR threshold (default 1.0 ATR), look for
   exhaustion signs:
   a. Wick ratio: last bar has a wick > 50% of total range in the direction of the move
      (long wick = counter-party stepping in).
   b. RSI extreme: RSI below 35 (long reversal after selloff) or above 65
      (short reversal after rally).
3. Entry trigger: a bar that closes in the OPPOSITE direction of the extended move.
4. Entry: close of the reversal bar.
5. Stop: beyond the extreme of the move (absolute low for longs, absolute high for shorts).
6. Target: 50% retracement of the total move (from anchor to extreme).

Start-loose defaults:
- Extended move: > 1.0 ATR (not 2.0)
- Wick ratio: > 50% (not 60%)
- RSI: 35/65 (not 25/75)
- No volume decline requirement initially
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.signals.models import Direction, Regime, Setup, SetupType, Signal, clamp_scan_start_to_today

logger = logging.getLogger(__name__)


class ExhaustionReversalSetup(Setup):
    """Exhaustion reversal detector.

    Identifies extended moves away from VWAP (or session open) that show
    exhaustion via wick rejection and RSI extremes, then triggers on a
    reversal bar closing in the opposite direction.
    """

    def __init__(
        self,
        min_atr_extension: float = 1.5,
        wick_ratio: float = 0.60,
        rsi_oversold: float = 30.0,
        rsi_overbought: float = 70.0,
        retrace_pct: float = 0.618,
        stop_buffer_atr: float = 0.1,
        min_rr: float = 1.5,
        scan_window: int = 50,
        debug_mode: bool = False,
    ) -> None:
        """Initialize exhaustion reversal setup.

        Args:
            min_atr_extension: Minimum move from anchor (VWAP/open) in ATR
                units to qualify as "extended".
            wick_ratio: Minimum wick-to-range ratio on the exhaustion bar
                in the direction of the move.
            rsi_oversold: RSI threshold for long reversal (price dropped).
            rsi_overbought: RSI threshold for short reversal (price rallied).
            retrace_pct: Target as percentage of total move to retrace
                (0.50 = 50% retracement).
            stop_buffer_atr: Extra buffer beyond the extreme for the stop,
                expressed in ATR units.
            min_rr: Minimum risk:reward ratio to emit a signal.
            scan_window: Only scan the last N bars for exhaustion patterns.
            debug_mode: When True, log detailed diagnostic info for every
                bar evaluated.
        """
        self.min_atr_extension = min_atr_extension
        self.wick_ratio = wick_ratio
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.retrace_pct = retrace_pct
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.scan_window = scan_window
        self.debug_mode = debug_mode

    @property
    def name(self) -> SetupType:
        return SetupType.EXHAUSTION_REVERSAL

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for exhaustion reversal setups.

        Args:
            data: OHLCV DataFrame with indicator columns. Required columns:
                open, high, low, close, volume, atr, rsi.
                Optional: vwap (falls back to first bar open as anchor).
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, etc.).
            context: Must include 'instrument'. Optional: 'regime', 'session',
                'mtf_confluence'.

        Returns:
            List of Signal objects for detected exhaustion reversal setups.
        """
        instrument = context.get("instrument", "ES")

        # Validate required columns
        required_cols = {"open", "high", "low", "close", "atr", "rsi"}
        missing = required_cols - set(data.columns)
        if missing:
            if self.debug_mode:
                logger.debug(
                    "ExhaustionReversal: skipping — missing columns: %s", missing
                )
            return []

        if len(data) < 3:
            if self.debug_mode:
                logger.debug(
                    "ExhaustionReversal: skipping — insufficient data (%d bars)",
                    len(data),
                )
            return []

        # Determine anchor price: VWAP if available, else first bar's open
        has_vwap = "vwap" in data.columns
        anchor_label = "VWAP"
        if not has_vwap:
            anchor_label = "session open"

        signals: list[Signal] = []

        scan_start = max(2, len(data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(data, scan_start)

        for i in range(scan_start, len(data)):
            bar = data.iloc[i]
            prev_bar = data.iloc[i - 1]
            ts = data.index[i]

            atr_val = bar["atr"]
            rsi_val = bar["rsi"]

            if pd.isna(atr_val) or atr_val <= 0:
                if self.debug_mode:
                    logger.debug(
                        "ExhaustionReversal [%s]: ATR invalid (%.4f), skipping",
                        ts, atr_val if not pd.isna(atr_val) else float("nan"),
                    )
                continue

            if pd.isna(rsi_val):
                if self.debug_mode:
                    logger.debug(
                        "ExhaustionReversal [%s]: RSI is NaN, skipping", ts
                    )
                continue

            # Anchor price
            if has_vwap and not pd.isna(bar.get("vwap")):
                anchor = bar["vwap"]
            else:
                anchor = data.iloc[0]["open"]

            # Distance from anchor in ATR units
            distance = (bar["close"] - anchor) / atr_val

            if self.debug_mode:
                logger.debug(
                    "ExhaustionReversal [%s]: close=%.2f anchor=%.2f "
                    "distance=%.2f ATR  RSI=%.1f",
                    ts, bar["close"], anchor, distance, rsi_val,
                )

            # -----------------------------------------------------------
            # Check for LONG reversal (price extended BELOW anchor)
            # -----------------------------------------------------------
            if distance <= -self.min_atr_extension and rsi_val <= self.rsi_oversold:
                if self._has_exhaustion_wick(bar, direction="long"):
                    if self._is_reversal_close(bar, prev_bar, direction="long"):
                        sig = self._build_long_signal(
                            ts=ts,
                            bar=bar,
                            scan_window=data.iloc[: i + 1],
                            anchor=anchor,
                            anchor_label=anchor_label,
                            atr_val=atr_val,
                            rsi_val=rsi_val,
                            distance_atr=abs(distance),
                            instrument=instrument,
                            levels=levels,
                            context=context,
                        )
                        if sig is not None:
                            signals.append(sig)
                            if self.debug_mode:
                                logger.debug(
                                    "ExhaustionReversal [%s]: LONG signal emitted "
                                    "— entry %.2f stop %.2f target %.2f R:R %.1f",
                                    ts, sig.entry_price, sig.stop_price,
                                    sig.target_price, sig.risk_reward,
                                )

            # -----------------------------------------------------------
            # Check for SHORT reversal (price extended ABOVE anchor)
            # -----------------------------------------------------------
            elif distance >= self.min_atr_extension and rsi_val >= self.rsi_overbought:
                if self._has_exhaustion_wick(bar, direction="short"):
                    if self._is_reversal_close(bar, prev_bar, direction="short"):
                        sig = self._build_short_signal(
                            ts=ts,
                            bar=bar,
                            scan_window=data.iloc[: i + 1],
                            anchor=anchor,
                            anchor_label=anchor_label,
                            atr_val=atr_val,
                            rsi_val=rsi_val,
                            distance_atr=abs(distance),
                            instrument=instrument,
                            levels=levels,
                            context=context,
                        )
                        if sig is not None:
                            signals.append(sig)
                            if self.debug_mode:
                                logger.debug(
                                    "ExhaustionReversal [%s]: SHORT signal emitted "
                                    "— entry %.2f stop %.2f target %.2f R:R %.1f",
                                    ts, sig.entry_price, sig.stop_price,
                                    sig.target_price, sig.risk_reward,
                                )

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "min_atr_extension": self.min_atr_extension,
            "wick_ratio": self.wick_ratio,
            "rsi_oversold": self.rsi_oversold,
            "rsi_overbought": self.rsi_overbought,
            "retrace_pct": self.retrace_pct,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "debug_mode": self.debug_mode,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _has_exhaustion_wick(self, bar: pd.Series, direction: str) -> bool:
        """Check if bar has a long wick in the direction of the move.

        For a *long* reversal (price dropped), the exhaustion wick is the
        *lower* wick — sellers pushed price down but buyers rejected it.
        For a *short* reversal (price rallied), the exhaustion wick is the
        *upper* wick.

        Args:
            bar: OHLCV bar data.
            direction: "long" (bullish reversal, look for lower wick) or
                "short" (bearish reversal, look for upper wick).

        Returns:
            True if the wick ratio exceeds the threshold.
        """
        candle_range = bar["high"] - bar["low"]
        if candle_range <= 0:
            return False

        if direction == "long":
            # Lower wick: distance from low to the lower of open/close
            wick = min(bar["open"], bar["close"]) - bar["low"]
        else:
            # Upper wick: distance from the higher of open/close to high
            wick = bar["high"] - max(bar["open"], bar["close"])

        ratio = wick / candle_range

        if self.debug_mode:
            logger.debug(
                "ExhaustionReversal: wick check direction=%s "
                "wick=%.4f range=%.4f ratio=%.2f threshold=%.2f => %s",
                direction, wick, candle_range, ratio, self.wick_ratio,
                ratio >= self.wick_ratio,
            )

        return ratio >= self.wick_ratio

    def _is_reversal_close(
        self, bar: pd.Series, prev_bar: pd.Series, direction: str
    ) -> bool:
        """Check that the bar closes in the opposite direction of the move.

        Args:
            bar: Current bar.
            prev_bar: Previous bar (used to confirm direction change).
            direction: "long" means we expect a bullish close (close > open),
                "short" means bearish close (close < open).

        Returns:
            True if the bar closes in the reversal direction.
        """
        if direction == "long":
            return bar["close"] > bar["open"]
        else:
            return bar["close"] < bar["open"]

    def _find_move_extreme(
        self, data: pd.DataFrame, direction: str
    ) -> float:
        """Find the extreme of the extended move in the scan window.

        Args:
            data: Bars within the scan window.
            direction: "long" (find the lowest low) or "short" (find the
                highest high).

        Returns:
            The extreme price.
        """
        if direction == "long":
            return float(data["low"].min())
        else:
            return float(data["high"].max())

    def _build_long_signal(
        self,
        ts: Any,
        bar: pd.Series,
        scan_window: pd.DataFrame,
        anchor: float,
        anchor_label: str,
        atr_val: float,
        rsi_val: float,
        distance_atr: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Build a LONG exhaustion reversal signal.

        Price extended below anchor, showed exhaustion wick, and closed
        bullish. Target is 50% retracement back toward anchor.
        """
        entry = bar["close"]
        extreme = self._find_move_extreme(scan_window, direction="long")
        stop = extreme - self.stop_buffer_atr * atr_val

        # Total move: from anchor down to the extreme
        total_move = anchor - extreme
        if total_move <= 0:
            return None

        target = extreme + total_move * self.retrace_pct

        risk = entry - stop
        if risk <= 0:
            return None
        reward = target - entry
        if reward <= 0:
            return None
        rr = reward / risk

        if rr < self.min_rr:
            if self.debug_mode:
                logger.debug(
                    "ExhaustionReversal: LONG rejected — R:R %.2f < min %.2f",
                    rr, self.min_rr,
                )
            return None

        # Wick ratio for the notes
        candle_range = bar["high"] - bar["low"]
        lower_wick = min(bar["open"], bar["close"]) - bar["low"]
        wick_pct = (lower_wick / candle_range * 100) if candle_range > 0 else 0

        scores = self._score_signal(
            bar=bar,
            scan_window=scan_window,
            anchor=anchor,
            atr_val=atr_val,
            rsi_val=rsi_val,
            distance_atr=distance_atr,
            rr=rr,
            direction="long",
            levels=levels,
            context=context,
        )

        regime_str = context.get("regime", "N/A")

        notes = (
            f"Exhaustion reversal LONG — {instrument} dropped {distance_atr:.1f} ATR "
            f"below {anchor_label} to {extreme:.2f}. RSI at {rsi_val:.0f}. "
            f"Long wick ({wick_pct:.0f}%) on {ts} bar showing buyers stepping in. "
            f"Reversal confirmed. Entry {entry:.2f} -> Stop {stop:.2f} -> "
            f"Target {target:.2f} (50% retrace, R:R {rr:.1f}). "
            f"Regime: {regime_str}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.EXHAUSTION_REVERSAL,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _build_short_signal(
        self,
        ts: Any,
        bar: pd.Series,
        scan_window: pd.DataFrame,
        anchor: float,
        anchor_label: str,
        atr_val: float,
        rsi_val: float,
        distance_atr: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Build a SHORT exhaustion reversal signal.

        Price extended above anchor, showed exhaustion wick, and closed
        bearish. Target is 50% retracement back toward anchor.
        """
        entry = bar["close"]
        extreme = self._find_move_extreme(scan_window, direction="short")
        stop = extreme + self.stop_buffer_atr * atr_val

        # Total move: from anchor up to the extreme
        total_move = extreme - anchor
        if total_move <= 0:
            return None

        target = extreme - total_move * self.retrace_pct

        risk = stop - entry
        if risk <= 0:
            return None
        reward = entry - target
        if reward <= 0:
            return None
        rr = reward / risk

        if rr < self.min_rr:
            if self.debug_mode:
                logger.debug(
                    "ExhaustionReversal: SHORT rejected — R:R %.2f < min %.2f",
                    rr, self.min_rr,
                )
            return None

        # Wick ratio for the notes
        candle_range = bar["high"] - bar["low"]
        upper_wick = bar["high"] - max(bar["open"], bar["close"])
        wick_pct = (upper_wick / candle_range * 100) if candle_range > 0 else 0

        scores = self._score_signal(
            bar=bar,
            scan_window=scan_window,
            anchor=anchor,
            atr_val=atr_val,
            rsi_val=rsi_val,
            distance_atr=distance_atr,
            rr=rr,
            direction="short",
            levels=levels,
            context=context,
        )

        regime_str = context.get("regime", "N/A")

        notes = (
            f"Exhaustion reversal SHORT — {instrument} rallied {distance_atr:.1f} ATR "
            f"above {anchor_label} to {extreme:.2f}. RSI at {rsi_val:.0f}. "
            f"Long wick ({wick_pct:.0f}%) on {ts} bar showing sellers stepping in. "
            f"Reversal confirmed. Entry {entry:.2f} -> Stop {stop:.2f} -> "
            f"Target {target:.2f} (50% retrace, R:R {rr:.1f}). "
            f"Regime: {regime_str}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.EXHAUSTION_REVERSAL,
            direction=Direction.SHORT,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _score_signal(
        self,
        bar: pd.Series,
        scan_window: pd.DataFrame,
        anchor: float,
        atr_val: float,
        rsi_val: float,
        distance_atr: float,
        rr: float,
        direction: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Calculate the six-dimension score breakdown.

        Dimensions:
            pattern_quality: How extreme was the move + how clean is the
                reversal candle (wick ratio + RSI extremity).
            level_confluence: Is the extreme near a key level (ONL, ONH,
                PDH, PDL, etc.)?
            volume_confirmation: Volume on the reversal bar relative to
                recent average.
            context_alignment: Session + regime. RANGING/CHOPPY boosts score.
            risk_reward: Mapped from raw R:R ratio.
            mtf_confluence: Multi-timeframe alignment from context.

        Args:
            bar: The reversal bar.
            scan_window: All bars up to and including the reversal bar.
            anchor: Anchor price (VWAP or session open).
            atr_val: Current ATR value.
            rsi_val: Current RSI value.
            distance_atr: Distance from anchor in ATR units.
            rr: Risk:reward ratio for this signal.
            direction: "long" or "short".
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Dict with six scoring dimensions, each 0.0-1.0.
        """
        # -- Pattern quality --
        # Component 1: Extension magnitude (more extended = higher quality)
        extension_score = min(1.0, distance_atr / 3.0)

        # Component 2: Wick quality
        candle_range = bar["high"] - bar["low"]
        if candle_range > 0:
            if direction == "long":
                wick = min(bar["open"], bar["close"]) - bar["low"]
            else:
                wick = bar["high"] - max(bar["open"], bar["close"])
            wick_quality = min(1.0, wick / candle_range)
        else:
            wick_quality = 0.0

        # Component 3: RSI extremity (further from 50 = more extreme)
        rsi_distance_from_50 = abs(rsi_val - 50.0)
        rsi_quality = min(1.0, rsi_distance_from_50 / 30.0)

        pattern_quality = (
            extension_score * 0.35
            + wick_quality * 0.40
            + rsi_quality * 0.25
        )

        # -- Level confluence --
        # Check if the move's extreme is near a key level
        extreme = self._find_move_extreme(scan_window, direction)
        level_confluence = self._level_confluence(extreme, levels, atr_val)

        # -- Volume confirmation --
        vol_score = 0.5  # Neutral default
        if "volume" in bar.index and "volume" in scan_window.columns:
            recent_avg_vol = scan_window["volume"].iloc[-10:].mean()
            if recent_avg_vol > 0 and not pd.isna(recent_avg_vol):
                reversal_vol = bar["volume"]
                if not pd.isna(reversal_vol):
                    vol_ratio = reversal_vol / recent_avg_vol
                    # Higher volume on reversal bar = stronger conviction
                    vol_score = min(1.0, vol_ratio / 2.0)

        # -- Context alignment --
        ctx_score = 0.4  # Base
        regime = context.get("regime", "")
        if regime in (Regime.RANGING.value, Regime.RANGING, "RANGING"):
            ctx_score += 0.3
        elif regime in (Regime.CHOPPY.value, Regime.CHOPPY, "CHOPPY"):
            ctx_score += 0.2
        # Trending is neutral — exhaustion reversals can still work at
        # the tail end of a trend, but don't boost.

        session = context.get("session", "")
        if session in ("NY_OPEN", "LONDON_US_OVERLAP"):
            ctx_score += 0.15
        elif session in ("AFTERNOON", "LONDON"):
            ctx_score += 0.10
        ctx_score = min(1.0, ctx_score)

        # -- Risk/reward --
        rr_score = min(1.0, rr / 4.0)

        # -- MTF confluence --
        mtf_mapping = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }
        mtf_val = mtf_mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": round(pattern_quality, 3),
            "level_confluence": round(level_confluence, 3),
            "volume_confirmation": round(vol_score, 3),
            "context_alignment": round(ctx_score, 3),
            "risk_reward": round(rr_score, 3),
            "mtf_confluence": round(mtf_val, 3),
        }

    def _level_confluence(
        self, price: float, levels: dict[str, float], atr: float
    ) -> float:
        """Score how many key levels are near the extreme price.

        Args:
            price: The extreme price of the move.
            levels: Key levels dict.
            atr: ATR value for proximity threshold.

        Returns:
            Confluence score from 0.0 to 1.0.
        """
        if atr <= 0:
            return 0.3

        threshold = 0.5 * atr
        confluent = 0
        level_keys = (
            "pdh", "pdl", "pdc", "onh", "onl",
            "or_high", "or_low", "vwap",
        )
        for key in level_keys:
            level = levels.get(key)
            if level is not None and abs(price - level) <= threshold:
                confluent += 1

        # 0 levels nearby = 0.2, each confluent level adds 0.2, cap at 1.0
        return min(1.0, 0.2 + confluent * 0.2)
