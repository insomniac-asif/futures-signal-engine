"""Momentum Burst setup detector.

Detects strong directional moves (3 consecutive same-direction bars totaling
> 0.75 ATR) followed by a brief pause and then resumption. This captures
continuation entries after an impulsive move has established direction but
briefly pauses to absorb counter-flow before continuing.

Detection logic:
1. Scan last 20 bars. Find 3 consecutive bars that all close in the same
   direction where total move > 0.75 ATR.
2. After the burst, look for a pause: a bar that closes in the OPPOSITE
   direction OR has body < 30% of burst bar average body.
3. After the pause, look for resumption: next bar closes in the burst
   direction (confirmation).
4. Entry: close of resumption bar.
5. Stop: beyond the pause bar extreme (high for shorts, low for longs).
6. Target: 0.75x the total burst distance from entry (conservative measured
   move).

Start loose:
- Burst: > 0.75 ATR across 3 bars (intentionally lenient).
- No volume requirement initially.
- Allow in any session.
- Allow in any regime.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)


class MomentumBurstSetup(Setup):
    """Momentum burst continuation detector.

    Identifies impulsive 3-bar directional moves followed by a single-bar
    pause and subsequent resumption. The setup captures the continuation
    after the market has shown strong directional intent.

    This setup is intentionally loose to cast a wide net during initial
    development. Filters (volume, session, regime) can be tightened once
    sufficient signal data has been collected.
    """

    def __init__(
        self,
        lookback_bars: int = 20,
        burst_bars: int = 3,
        min_burst_atr: float = 1.2,
        pause_body_ratio: float = 0.30,
        target_burst_multiple: float = 1.0,
        debug_mode: bool = False,
    ) -> None:
        """Initialize momentum burst setup.

        Args:
            lookback_bars: How many bars back from the current bar to scan
                for burst patterns.
            burst_bars: Number of consecutive same-direction bars required
                to qualify as a burst.
            min_burst_atr: Minimum total move across burst bars expressed
                as a multiple of the current ATR.
            pause_body_ratio: A bar qualifies as a pause if its body is less
                than this fraction of the average burst bar body.
            target_burst_multiple: Target distance is this fraction of the
                total burst distance, measured from the entry price.
            debug_mode: When True, log every burst detected, every pause
                evaluated, and every filter applied. Useful for tuning
                parameters without reading backtester output.
        """
        self.lookback_bars = lookback_bars
        self.burst_bars = burst_bars
        self.min_burst_atr = min_burst_atr
        self.pause_body_ratio = pause_body_ratio
        self.target_burst_multiple = target_burst_multiple
        self.debug_mode = debug_mode

    @property
    def name(self) -> SetupType:
        return SetupType.MOMENTUM_BURST

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for momentum burst setups.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Must contain
                at least 'open', 'high', 'low', 'close', 'volume', and 'atr'
                columns.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, vwap, etc.).
                Used only for confluence scoring.
            context: Must include 'instrument' (str). Optional: 'session',
                'regime', 'calendar_events', 'rth_start', 'mtf_confluence'.

        Returns:
            List of Signal objects. At most one signal per scan (the most
            recent valid burst-pause-resumption pattern).
        """
        instrument = context.get("instrument", "ES")

        required = {"open", "high", "low", "close", "volume", "atr"}
        if not required.issubset(data.columns) or data.empty:
            if self.debug_mode:
                logger.debug("MomentumBurst: missing required columns or empty data")
            return []

        if not isinstance(data.index, pd.DatetimeIndex):
            if self.debug_mode:
                logger.debug("MomentumBurst: index is not DatetimeIndex")
            return []

        # Need at least burst_bars + pause(1) + resumption(1) + some history
        min_required = self.burst_bars + 2
        if len(data) < min_required:
            if self.debug_mode:
                logger.debug(
                    "MomentumBurst: not enough bars (%d < %d)",
                    len(data), min_required,
                )
            return []

        signals: list[Signal] = []

        # Scan backwards from the most recent bar looking for the pattern
        n = len(data)
        scan_start = max(0, n - self.lookback_bars)

        # The resumption bar must be at index >= burst_bars + 1
        # (burst occupies burst_bars indices, pause is 1, resumption is 1)
        earliest_resumption = scan_start + self.burst_bars + 1

        for resume_idx in range(n - 1, earliest_resumption - 1, -1):
            signal = self._check_pattern_at(
                data, resume_idx, instrument, levels, context,
            )
            if signal is not None:
                signals.append(signal)
                break  # Return first (most recent) valid pattern

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "lookback_bars": self.lookback_bars,
            "burst_bars": self.burst_bars,
            "min_burst_atr": self.min_burst_atr,
            "pause_body_ratio": self.pause_body_ratio,
            "target_burst_multiple": self.target_burst_multiple,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_pattern_at(
        self,
        data: pd.DataFrame,
        resume_idx: int,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Check if the bar at resume_idx is a valid resumption bar.

        The pattern is: [burst_bar_0, ..., burst_bar_N-1, pause_bar, resume_bar].
        So resume_idx must have a pause bar immediately before it and burst
        bars before that.

        Args:
            data: Full OHLCV DataFrame.
            resume_idx: Positional index of the candidate resumption bar.
            instrument: Contract symbol.
            levels: Key levels dict for scoring.
            context: Full context dict.

        Returns:
            A Signal if the full burst-pause-resumption pattern is valid, else None.
        """
        pause_idx = resume_idx - 1
        burst_end_idx = pause_idx - 1
        burst_start_idx = burst_end_idx - (self.burst_bars - 1)

        if burst_start_idx < 0:
            return None

        # ---- Step 1: Detect burst (3 consecutive same-direction bars) ----
        burst_direction = self._detect_burst(data, burst_start_idx, burst_end_idx)
        if burst_direction is None:
            return None

        # ---- Step 2: Verify burst magnitude vs ATR ----
        burst_slice = data.iloc[burst_start_idx: burst_end_idx + 1]
        atr = float(data.iloc[resume_idx].get("atr", 0))
        if atr <= 0:
            if self.debug_mode:
                logger.debug(
                    "MomentumBurst: ATR <= 0 at index %d, skipping", resume_idx,
                )
            return None

        if burst_direction == Direction.LONG:
            total_move = float(
                burst_slice["close"].iloc[-1] - burst_slice["open"].iloc[0]
            )
        else:
            total_move = float(
                burst_slice["open"].iloc[0] - burst_slice["close"].iloc[-1]
            )

        if total_move <= 0:
            return None

        burst_atr_ratio = total_move / atr

        if burst_atr_ratio < self.min_burst_atr:
            if self.debug_mode:
                logger.debug(
                    "MomentumBurst: burst at bar %d-%d too small "
                    "(%.2f pts = %.2fx ATR, need %.2fx). Direction: %s",
                    burst_start_idx, burst_end_idx,
                    total_move, burst_atr_ratio, self.min_burst_atr,
                    burst_direction.value,
                )
            return None

        if self.debug_mode:
            logger.debug(
                "MomentumBurst: BURST DETECTED bars %d-%d — %s, "
                "%.2f pts (%.2fx ATR). Checking pause...",
                burst_start_idx, burst_end_idx,
                burst_direction.value, total_move, burst_atr_ratio,
            )

        # ---- Step 3: Check pause bar ----
        pause_bar = data.iloc[pause_idx]
        if not self._is_pause_bar(pause_bar, burst_slice, burst_direction):
            if self.debug_mode:
                pause_body = abs(float(pause_bar["close"]) - float(pause_bar["open"]))
                avg_burst_body = self._avg_burst_body(burst_slice)
                logger.debug(
                    "MomentumBurst: bar %d is NOT a valid pause. "
                    "Pause body=%.2f, avg burst body=%.2f (ratio=%.2f), "
                    "pause closed %s vs burst direction %s",
                    pause_idx, pause_body, avg_burst_body,
                    pause_body / avg_burst_body if avg_burst_body > 0 else 0,
                    "UP" if pause_bar["close"] > pause_bar["open"] else "DOWN",
                    burst_direction.value,
                )
            return None

        if self.debug_mode:
            logger.debug(
                "MomentumBurst: pause bar at index %d confirmed. "
                "Checking resumption...",
                pause_idx,
            )

        # ---- Step 4: Check resumption bar ----
        resume_bar = data.iloc[resume_idx]
        if not self._is_resumption_bar(resume_bar, burst_direction):
            if self.debug_mode:
                logger.debug(
                    "MomentumBurst: bar %d is NOT a valid resumption. "
                    "Closed %s, need %s",
                    resume_idx,
                    "UP" if resume_bar["close"] > resume_bar["open"] else "DOWN",
                    burst_direction.value,
                )
            return None

        if self.debug_mode:
            logger.debug(
                "MomentumBurst: FULL PATTERN CONFIRMED at bar %d. "
                "Building signal...",
                resume_idx,
            )

        # ---- Step 5: Build the signal ----
        return self._build_signal(
            data=data,
            burst_slice=burst_slice,
            pause_bar=pause_bar,
            resume_bar=resume_bar,
            resume_idx=resume_idx,
            burst_direction=burst_direction,
            total_move=total_move,
            burst_atr_ratio=burst_atr_ratio,
            atr=atr,
            instrument=instrument,
            levels=levels,
            context=context,
        )

    def _detect_burst(
        self,
        data: pd.DataFrame,
        start_idx: int,
        end_idx: int,
    ) -> Direction | None:
        """Check if bars from start_idx to end_idx form a directional burst.

        All bars must close in the same direction (all bullish or all bearish).

        Args:
            data: Full OHLCV DataFrame.
            start_idx: First bar index of the candidate burst.
            end_idx: Last bar index of the candidate burst (inclusive).

        Returns:
            Direction.LONG if all bars are bullish, Direction.SHORT if all
            bearish, None if mixed.
        """
        bullish_count = 0
        bearish_count = 0

        for i in range(start_idx, end_idx + 1):
            bar = data.iloc[i]
            if bar["close"] > bar["open"]:
                bullish_count += 1
            elif bar["close"] < bar["open"]:
                bearish_count += 1
            else:
                # Doji (close == open) does not count as directional
                return None

        total = end_idx - start_idx + 1
        if bullish_count == total:
            return Direction.LONG
        if bearish_count == total:
            return Direction.SHORT
        return None

    def _avg_burst_body(self, burst_slice: pd.DataFrame) -> float:
        """Calculate the average absolute body size of burst bars.

        Args:
            burst_slice: DataFrame slice containing only the burst bars.

        Returns:
            Mean of abs(close - open) across burst bars.
        """
        bodies = (burst_slice["close"] - burst_slice["open"]).abs()
        return float(bodies.mean())

    def _is_pause_bar(
        self,
        pause_bar: pd.Series,
        burst_slice: pd.DataFrame,
        burst_direction: Direction,
    ) -> bool:
        """Check if a bar qualifies as a pause after the burst.

        A bar is a pause if:
        - It closes in the OPPOSITE direction of the burst, OR
        - Its body is < pause_body_ratio of the average burst bar body.

        Args:
            pause_bar: The candidate pause bar.
            burst_slice: The burst bars (for computing average body).
            burst_direction: Direction of the preceding burst.

        Returns:
            True if the bar qualifies as a pause.
        """
        pause_open = float(pause_bar["open"])
        pause_close = float(pause_bar["close"])
        pause_body = abs(pause_close - pause_open)

        # Criterion A: opposite direction close
        if burst_direction == Direction.LONG and pause_close < pause_open:
            return True
        if burst_direction == Direction.SHORT and pause_close > pause_open:
            return True

        # Criterion B: tiny body relative to burst bars
        avg_body = self._avg_burst_body(burst_slice)
        if avg_body > 0 and pause_body < avg_body * self.pause_body_ratio:
            return True

        return False

    def _is_resumption_bar(
        self,
        resume_bar: pd.Series,
        burst_direction: Direction,
    ) -> bool:
        """Check if the bar closes in the burst direction (resumption).

        Args:
            resume_bar: The candidate resumption bar.
            burst_direction: Direction of the original burst.

        Returns:
            True if the bar confirms resumption in the burst direction.
        """
        if burst_direction == Direction.LONG:
            return float(resume_bar["close"]) > float(resume_bar["open"])
        return float(resume_bar["close"]) < float(resume_bar["open"])

    def _build_signal(
        self,
        data: pd.DataFrame,
        burst_slice: pd.DataFrame,
        pause_bar: pd.Series,
        resume_bar: pd.Series,
        resume_idx: int,
        burst_direction: Direction,
        total_move: float,
        burst_atr_ratio: float,
        atr: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal:
        """Build a fully-scored Signal for a momentum burst pattern.

        Args:
            data: Full OHLCV DataFrame.
            burst_slice: The burst bars.
            pause_bar: The pause bar following the burst.
            resume_bar: The resumption bar (entry bar).
            resume_idx: Positional index of the resumption bar in data.
            burst_direction: LONG or SHORT.
            total_move: Total point move across the burst.
            burst_atr_ratio: total_move / ATR.
            atr: Current ATR value.
            instrument: Contract symbol.
            levels: Key levels for scoring.
            context: Full context dict.

        Returns:
            A fully populated Signal.
        """
        entry = float(resume_bar["close"])

        # Stop: beyond the pause bar extreme
        if burst_direction == Direction.LONG:
            stop = float(pause_bar["low"])
            target = entry + total_move * self.target_burst_multiple
        else:
            stop = float(pause_bar["high"])
            target = entry - total_move * self.target_burst_multiple

        risk = abs(entry - stop)
        reward = abs(target - entry)
        rr = reward / risk if risk > 0 else 0.0

        # Burst start and end prices for the notes
        burst_start_price = float(burst_slice["open"].iloc[0])
        burst_end_price = float(burst_slice["close"].iloc[-1])

        # Average volume of burst bars vs 20-bar average
        burst_avg_volume = float(burst_slice["volume"].mean())
        lookback_start = max(0, resume_idx - 20)
        avg_volume_20 = float(data.iloc[lookback_start:resume_idx]["volume"].mean())
        volume_ratio = burst_avg_volume / avg_volume_20 if avg_volume_20 > 0 else 1.0

        # --- Scoring ---
        scores = self._score(
            burst_atr_ratio=burst_atr_ratio,
            volume_ratio=volume_ratio,
            rr=rr,
            entry=entry,
            burst_start_price=burst_start_price,
            burst_end_price=burst_end_price,
            atr=atr,
            levels=levels,
            context=context,
        )

        # --- Notes ---
        dir_label = "LONG" if burst_direction == Direction.LONG else "SHORT"
        regime = context.get("regime", "N/A")
        session = context.get("session", "N/A")
        pause_price = float(pause_bar["close"])

        notes = (
            f"Momentum burst {dir_label} — "
            f"{self.burst_bars}-bar {'rally' if burst_direction == Direction.LONG else 'sell-off'} "
            f"of {total_move:.2f} points ({burst_atr_ratio:.1f}x ATR) "
            f"from {burst_start_price:.2f} to {burst_end_price:.2f}. "
            f"Paused at {pause_price:.2f} (pullback bar). "
            f"Resumption confirmed at {entry:.2f}. "
            f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} "
            f"(R:R {rr:.1f}). "
            f"Volume {volume_ratio:.1f}x average on burst. "
            f"Regime: {regime}"
        )

        if self.debug_mode:
            logger.debug(
                "MomentumBurst: SIGNAL BUILT — %s %s entry=%.2f stop=%.2f "
                "target=%.2f rr=%.1f conviction=%.2f session=%s regime=%s",
                instrument, dir_label, entry, stop, target, rr,
                sum(scores.values()) / len(scores) * 5 if scores else 0,
                session, regime,
            )

        return Signal(
            timestamp=data.index[resume_idx],
            instrument=instrument,
            setup_type=SetupType.MOMENTUM_BURST,
            direction=burst_direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        burst_atr_ratio: float,
        volume_ratio: float,
        rr: float,
        entry: float,
        burst_start_price: float,
        burst_end_price: float,
        atr: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Calculate the full score breakdown.

        Dimensions:
            pattern_quality: burst size relative to ATR (bigger = cleaner).
            volume_confirmation: burst bar average volume vs 20-bar average.
            context_alignment: session + regime bonuses.
            risk_reward: R:R mapped to 0-1 scale.
            mtf_confluence: multi-timeframe alignment from context.
            level_confluence: whether the burst starts from or ends at a key
                level.

        Args:
            burst_atr_ratio: Total burst move / ATR.
            volume_ratio: Average burst bar volume / 20-bar average volume.
            rr: Risk-reward ratio.
            entry: Entry price.
            burst_start_price: Opening price of the first burst bar.
            burst_end_price: Closing price of the last burst bar.
            atr: Current ATR value.
            levels: Key levels for confluence check.
            context: Full context dict.

        Returns:
            Dict of dimension name to score (each 0.0 - 1.0).
        """
        pattern = self._score_pattern(burst_atr_ratio)
        volume = self._score_volume(volume_ratio)
        ctx = self._score_context(context)
        rr_score = min(1.0, rr / 3.0)
        mtf = self._score_mtf(context)
        level = self._score_level_confluence(
            burst_start_price, burst_end_price, entry, levels, atr,
        )

        return {
            "pattern_quality": pattern,
            "volume_confirmation": volume,
            "context_alignment": ctx,
            "risk_reward": rr_score,
            "mtf_confluence": mtf,
            "level_confluence": level,
        }

    def _score_pattern(self, burst_atr_ratio: float) -> float:
        """Score pattern quality based on burst magnitude.

        A burst of exactly 0.75 ATR (the minimum) scores 0.4. A burst of
        2.0 ATR or more scores 1.0. Linear interpolation between.

        Args:
            burst_atr_ratio: Total burst move / ATR.

        Returns:
            Score between 0.0 and 1.0.
        """
        if burst_atr_ratio <= 0:
            return 0.0
        # Map 0.75 -> 0.4, 2.0 -> 1.0 linearly, clamped
        score = 0.4 + (burst_atr_ratio - self.min_burst_atr) * (0.6 / (2.0 - self.min_burst_atr))
        return max(0.0, min(1.0, score))

    def _score_volume(self, volume_ratio: float) -> float:
        """Score volume confirmation from burst volume vs 20-bar average.

        No volume requirement for this setup (start loose), but higher
        volume still gets a better score.

        Args:
            volume_ratio: Average burst bar volume / 20-bar average volume.

        Returns:
            Score between 0.0 and 1.0.
        """
        if volume_ratio <= 0:
            return 0.3  # Default when volume data is missing
        # Map: 0.5x -> 0.2, 1.0x -> 0.5, 2.0x -> 1.0
        score = volume_ratio * 0.5
        return max(0.0, min(1.0, score))

    def _score_context(self, context: dict[str, Any]) -> float:
        """Score session and regime alignment.

        All sessions and regimes are allowed (start loose), but trending
        regime and active sessions get bonuses.

        Args:
            context: Must contain optional 'session' and 'regime' keys.

        Returns:
            Score between 0.0 and 1.0.
        """
        score = 0.5  # Baseline — any session/regime is fine

        session = context.get("session", "")
        if session in ("NY_OPEN", "LONDON_US_OVERLAP"):
            score += 0.2
        elif session in ("AFTERNOON", "LONDON"):
            score += 0.1

        regime = context.get("regime", "")
        if regime in ("TRENDING",):
            score += 0.2
        elif regime in ("RANGING",):
            score += 0.1
        # CHOPPY gets no bonus but is not filtered out

        return min(1.0, score)

    def _score_mtf(self, context: dict[str, Any]) -> float:
        """Map multi-timeframe confluence from context to a 0-1 score.

        Args:
            context: May contain 'mtf_confluence' key.

        Returns:
            Score between 0.0 and 1.0.
        """
        mapping = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }
        return mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

    def _score_level_confluence(
        self,
        burst_start: float,
        burst_end: float,
        entry: float,
        levels: dict[str, float],
        atr: float,
    ) -> float:
        """Score whether the burst starts from or ends at a key level.

        Checks if any key level (pdh, pdl, pdc, onh, onl, vwap) is within
        0.5 ATR of the burst start, burst end, or entry price. Each
        confluence adds to the score.

        Args:
            burst_start: Opening price of the first burst bar.
            burst_end: Closing price of the last burst bar.
            entry: Entry price (resumption bar close).
            levels: Key levels dict.
            atr: Current ATR value.

        Returns:
            Score between 0.0 and 1.0.
        """
        if atr <= 0:
            return 0.3

        threshold = 0.5 * atr
        price_points = [burst_start, burst_end, entry]
        level_keys = ("pdh", "pdl", "pdc", "onh", "onl", "vwap")

        confluent = 0
        for price in price_points:
            for key in level_keys:
                val = levels.get(key)
                if val is not None and abs(price - val) <= threshold:
                    confluent += 1
                    break  # Count each price point only once

        # 0 confluent -> 0.2, 1 -> 0.5, 2 -> 0.75, 3 -> 1.0
        return min(1.0, 0.2 + confluent * 0.27)
