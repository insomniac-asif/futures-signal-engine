"""Key Level Breakout setup detector.

Two entry modes:

MODE A -- Break and pullback (higher win rate):
1. Price breaks through a key level (candle closes beyond level + 0.2 ATR minimum).
2. Within the next 8 bars, price pulls back toward the broken level (within 0.15 ATR).
3. Entry: pullback touch price.
4. Stop: other side of level + 0.5 ATR.
5. Target: next key level in break direction, or 2x stop distance.

MODE B -- Momentum break (faster):
1. Break candle body > 0.2 ATR AND close beyond level.
2. Volume on break bar > 0.8x the 20-bar average.
3. Entry: close of break bar.
4. Stop: midpoint of break bar.
5. Target: break bar range as measured move.

Filters are intentionally lenient -- tighten after backtesting.
Levels used: pdh, pdc, onh, onl, or_high, or_low (NOT pdl).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today

logger = logging.getLogger(__name__)


class LevelBreakSetup(Setup):
    """Key level breakout detector with pullback and momentum modes."""

    def __init__(
        self,
        break_threshold_atr: float = 0.2,
        pullback_proximity_atr: float = 0.15,
        pullback_lookback: int = 8,
        stop_buffer_atr: float = 0.5,
        momentum_volume_ratio: float = 0.8,
        momentum_body_atr: float = 0.2,
        min_rr: float = 1.0,
        scan_window: int = 50,
        debug_mode: bool = False,
    ) -> None:
        """Initialize level break setup.

        Args:
            break_threshold_atr: Minimum close distance beyond level (in ATR
                units) to qualify as a valid break.
            pullback_proximity_atr: How close price must retrace to the broken
                level (in ATR units) for a Mode A pullback entry.
            pullback_lookback: Maximum bars after the break to wait for a
                pullback (Mode A).
            stop_buffer_atr: Stop placed this many ATR beyond the level on the
                wrong side (Mode A).
            momentum_volume_ratio: Minimum volume ratio (break bar / 20-bar
                avg) for Mode B.
            momentum_body_atr: Minimum candle body size in ATR for Mode B.
            min_rr: Minimum risk:reward to emit a signal.
            scan_window: Only scan the last N bars for break detection. Full
                history is still used for indicators. Default 50 bars (~4h on
                5m data) prevents stale breaks from days-old data.
            debug_mode: When True, log every potential setup and every filter
                that blocks it.
        """
        self.break_threshold_atr = break_threshold_atr
        self.pullback_proximity_atr = pullback_proximity_atr
        self.pullback_lookback = pullback_lookback
        self.stop_buffer_atr = stop_buffer_atr
        self.momentum_volume_ratio = momentum_volume_ratio
        self.momentum_body_atr = momentum_body_atr
        self.min_rr = min_rr
        self.scan_window = scan_window
        self.debug_mode = debug_mode

    @property
    def name(self) -> SetupType:
        return SetupType.LEVEL_BREAK

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for key level breakout setups.

        Args:
            data: OHLCV DataFrame with at least columns ``open``, ``high``,
                ``low``, ``close``, ``volume``, ``atr``.
            levels: Key levels dict. Recognised keys: ``pdh``, ``pdc``,
                ``onh``, ``onl``, ``or_high``, ``or_low``.
            context: Must include ``instrument`` (str). Optional: ``session``,
                ``regime``, ``mtf_confluence``.

        Returns:
            List of :class:`Signal` objects for detected level break setups.
        """
        instrument: str = context.get("instrument", "ES")

        if "atr" not in data.columns or data.empty:
            self._debug("Skipped: 'atr' column missing or data empty.")
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            self._debug("Skipped: index is not DatetimeIndex.")
            return []
        if len(data) < 5:
            self._debug("Skipped: fewer than 5 bars.")
            return []

        active_levels = self._collect_levels(levels)
        if not active_levels:
            self._debug("Skipped: no active levels collected.")
            return []

        atr_series = data["atr"].dropna()
        if atr_series.empty:
            self._debug("Skipped: ATR series entirely NaN.")
            return []
        current_atr: float = float(atr_series.iloc[-1])
        if current_atr <= 0:
            self._debug("Skipped: current ATR <= 0.")
            return []

        vol_avg = data["volume"].rolling(20, min_periods=5).mean()

        signals: list[Signal] = []
        broken_levels: set[str] = set()

        scan_start = max(2, len(data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(data, scan_start)

        for i in range(scan_start, len(data)):
            bar = data.iloc[i]
            prev_bar = data.iloc[i - 1]
            ts = data.index[i]
            avg_vol = (
                float(vol_avg.iloc[i])
                if i < len(vol_avg) and pd.notna(vol_avg.iloc[i])
                else float(data["volume"].mean())
            )

            for level_name, level_price in active_levels:
                if level_name in broken_levels:
                    continue

                # ---- Detect break (requires transition: prev bar on the other side) ----
                break_dir = self._detect_break(bar, prev_bar, level_price, current_atr)
                if break_dir is None:
                    continue

                self._debug(
                    f"Break detected: {break_dir.value} through "
                    f"{level_name.upper()} ({level_price}) at bar {ts}."
                )

                # ---- Try Mode A (pullback) first ----
                mode_a_signal = self._try_pullback_mode(
                    data, i, level_name, level_price, break_dir,
                    current_atr, avg_vol, active_levels, instrument,
                    levels, context,
                )
                if mode_a_signal is not None:
                    signals.append(mode_a_signal)
                    broken_levels.add(level_name)
                    continue

                # ---- Fall through to Mode B (momentum) ----
                mode_b_signal = self._try_momentum_mode(
                    bar, ts, level_name, level_price, break_dir,
                    current_atr, avg_vol, active_levels, instrument,
                    levels, context,
                )
                if mode_b_signal is not None:
                    signals.append(mode_b_signal)
                    broken_levels.add(level_name)
                    continue

                self._debug(
                    f"Neither mode triggered for {level_name.upper()} break."
                )

            # Cap total signals per scan
            if len(signals) >= 3:
                break

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "break_threshold_atr": self.break_threshold_atr,
            "pullback_proximity_atr": self.pullback_proximity_atr,
            "pullback_lookback": self.pullback_lookback,
            "stop_buffer_atr": self.stop_buffer_atr,
            "momentum_volume_ratio": self.momentum_volume_ratio,
            "momentum_body_atr": self.momentum_body_atr,
            "min_rr": self.min_rr,
            "scan_window": self.scan_window,
        }

    # ------------------------------------------------------------------
    # Level collection (mirrors level_rejection, minus pdl)
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_levels(levels: dict[str, float]) -> list[tuple[str, float]]:
        """Collect valid key levels, excluding pdl.

        pdl is excluded because historical analysis showed poor results
        for breakouts through previous-day lows.
        """
        result: list[tuple[str, float]] = []
        for key in ("pdh", "pdc", "onh", "onl", "or_high", "or_low"):
            val = levels.get(key)
            if val is not None:
                result.append((key, float(val)))
        return result

    # ------------------------------------------------------------------
    # Break detection
    # ------------------------------------------------------------------

    def _detect_break(
        self,
        bar: pd.Series,
        prev_bar: pd.Series,
        level: float,
        atr: float,
    ) -> Direction | None:
        """Determine if this bar closes decisively beyond a level.

        A break requires:
        1. Current bar closes at least ``break_threshold_atr`` ATR past level.
        2. Previous bar's close was NOT already beyond the level (transition
           check). This prevents detecting stale "breaks" on bars that were
           already far past the level from historical data.

        Returns:
            Direction of the break or None.
        """
        threshold = self.break_threshold_atr * atr

        if bar["close"] > level + threshold:
            if prev_bar["close"] <= level + threshold:
                return Direction.LONG
        if bar["close"] < level - threshold:
            if prev_bar["close"] >= level - threshold:
                return Direction.SHORT
        return None

    # ------------------------------------------------------------------
    # Mode A: Break + Pullback
    # ------------------------------------------------------------------

    def _try_pullback_mode(
        self,
        data: pd.DataFrame,
        break_idx: int,
        level_name: str,
        level_price: float,
        direction: Direction,
        atr: float,
        avg_vol: float,
        active_levels: list[tuple[str, float]],
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Attempt a Mode A (pullback) entry after a level break.

        Scans up to ``pullback_lookback`` bars after the break bar looking
        for a pullback within ``pullback_proximity_atr`` ATR of the broken
        level.
        """
        proximity = self.pullback_proximity_atr * atr
        end_idx = min(break_idx + 1 + self.pullback_lookback, len(data))

        for j in range(break_idx + 1, end_idx):
            pb_bar = data.iloc[j]
            ts = data.index[j]

            if direction == Direction.LONG:
                # Pullback: low comes within proximity of the broken level
                # (price fell back toward the level from above)
                distance_to_level = pb_bar["low"] - level_price
                pulled_back = distance_to_level <= proximity
                # Must not violate the level (close back below it)
                still_holding = pb_bar["close"] > level_price
            else:
                distance_to_level = level_price - pb_bar["high"]
                pulled_back = distance_to_level <= proximity
                still_holding = pb_bar["close"] < level_price

            if not pulled_back or not still_holding:
                self._debug(
                    f"  Mode A bar {j}: no pullback yet "
                    f"(pulled_back={pulled_back}, holding={still_holding})."
                )
                continue

            # We have a pullback entry
            if direction == Direction.LONG:
                entry = pb_bar["low"]  # touch price on the pullback
                stop = level_price - self.stop_buffer_atr * atr
                target = self._find_next_level(
                    entry, active_levels, atr, Direction.LONG,
                )
                # Ensure target is at least 2x stop distance
                min_target = entry + 2.0 * abs(entry - stop)
                if target < min_target:
                    target = min_target
            else:
                entry = pb_bar["high"]
                stop = level_price + self.stop_buffer_atr * atr
                target = self._find_next_level(
                    entry, active_levels, atr, Direction.SHORT,
                )
                max_target = entry - 2.0 * abs(entry - stop)
                if target > max_target:
                    target = max_target

            # Validate stop/target relationship — skip inverted signals
            if direction == Direction.LONG and (stop >= entry or target <= entry):
                self._debug(f"  Mode A bar {j}: inverted LONG (stop={stop:.2f} >= entry={entry:.2f}), skipping.")
                continue
            if direction == Direction.SHORT and (stop <= entry or target >= entry):
                self._debug(f"  Mode A bar {j}: inverted SHORT (stop={stop:.2f} <= entry={entry:.2f}), skipping.")
                continue

            risk = abs(entry - stop)
            reward = abs(target - entry)
            if risk <= 0:
                self._debug(f"  Mode A bar {j}: risk <= 0, skipping.")
                continue
            rr = reward / risk
            if rr < self.min_rr:
                self._debug(
                    f"  Mode A bar {j}: R:R {rr:.2f} < min {self.min_rr}."
                )
                continue

            break_bar = data.iloc[break_idx]
            break_bar_vol = float(break_bar["volume"])
            scores = self._score(
                break_bar, level_name, level_price, atr,
                avg_vol, rr, active_levels, levels, context,
            )

            vol_desc = (
                f"{break_bar_vol / avg_vol:.1f}x volume"
                if avg_vol > 0
                else "volume N/A"
            )
            notes = (
                f"Level break {direction.value} (pullback mode) -- "
                f"price broke {'above' if direction == Direction.LONG else 'below'} "
                f"{level_name.upper()} ({level_price:.2f}) with {vol_desc}, "
                f"pulled back to {entry:.2f} for retest entry. "
                f"Stop {stop:.2f}, Target {target:.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'N/A')}"
            )

            return Signal(
                timestamp=ts,
                instrument=instrument,
                setup_type=SetupType.LEVEL_BREAK,
                direction=direction,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=notes,
            )

        self._debug("  Mode A: no pullback found within lookback window.")
        return None

    # ------------------------------------------------------------------
    # Mode B: Momentum Break
    # ------------------------------------------------------------------

    def _try_momentum_mode(
        self,
        bar: pd.Series,
        ts: Any,
        level_name: str,
        level_price: float,
        direction: Direction,
        atr: float,
        avg_vol: float,
        active_levels: list[tuple[str, float]],
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Attempt a Mode B (momentum) entry on the break bar itself.

        Requires the break candle to have body > ``momentum_body_atr`` ATR
        and volume >= ``momentum_volume_ratio`` * 20-bar average.
        """
        body = abs(bar["close"] - bar["open"])
        candle_range = bar["high"] - bar["low"]

        if body < self.momentum_body_atr * atr:
            self._debug(
                f"  Mode B: body {body:.2f} < threshold "
                f"{self.momentum_body_atr * atr:.2f}."
            )
            return None

        vol_ratio = float(bar["volume"]) / avg_vol if avg_vol > 0 else 0.0
        if vol_ratio < self.momentum_volume_ratio:
            self._debug(
                f"  Mode B: volume ratio {vol_ratio:.2f} < threshold "
                f"{self.momentum_volume_ratio}."
            )
            return None

        entry = float(bar["close"])
        bar_mid = (bar["high"] + bar["low"]) / 2.0
        stop = bar_mid

        if direction == Direction.LONG:
            target = entry + candle_range  # measured move
        else:
            target = entry - candle_range

        # Validate stop/target relationship
        if direction == Direction.LONG and (stop >= entry or target <= entry):
            self._debug(f"  Mode B: inverted LONG signal, skipping.")
            return None
        if direction == Direction.SHORT and (stop <= entry or target >= entry):
            self._debug(f"  Mode B: inverted SHORT signal, skipping.")
            return None

        risk = abs(entry - stop)
        reward = abs(target - entry)
        if risk <= 0:
            self._debug("  Mode B: risk <= 0, skipping.")
            return None
        rr = reward / risk
        if rr < self.min_rr:
            self._debug(f"  Mode B: R:R {rr:.2f} < min {self.min_rr}.")
            return None

        scores = self._score(
            bar, level_name, level_price, atr,
            avg_vol, rr, active_levels, levels, context,
        )

        vol_desc = f"{vol_ratio:.1f}x volume" if avg_vol > 0 else "volume N/A"
        notes = (
            f"Level break {direction.value} (momentum mode) -- "
            f"price broke {'above' if direction == Direction.LONG else 'below'} "
            f"{level_name.upper()} ({level_price:.2f}) with {vol_desc}, "
            f"candle body {body:.2f} pts. "
            f"Entry {entry:.2f}, Stop {stop:.2f}, Target {target:.2f} "
            f"(R:R {rr:.1f}). "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.LEVEL_BREAK,
            direction=direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Target helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_next_level(
        price: float,
        levels: list[tuple[str, float]],
        atr: float,
        direction: Direction,
    ) -> float:
        """Find the next key level in the given direction.

        Falls back to 2x ATR from price if no suitable level exists.
        """
        if direction == Direction.LONG:
            above = [lp for _, lp in levels if lp > price + 0.5 * atr]
            return min(above) if above else price + 2.0 * atr
        else:
            below = [lp for _, lp in levels if lp < price - 0.5 * atr]
            return max(below) if below else price - 2.0 * atr

    # ------------------------------------------------------------------
    # Scoring (6 dimensions, same structure as other setups)
    # ------------------------------------------------------------------

    def _score(
        self,
        bar: pd.Series,
        level_name: str,
        level_price: float,
        atr: float,
        avg_vol: float,
        rr: float,
        active_levels: list[tuple[str, float]],
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Compute per-dimension scores for the signal.

        Dimensions:
            pattern_quality: How decisive was the break (candle size / ATR).
            level_confluence: Weight of the level that broke. ONH/ONL highest,
                PDC mid, OR levels lower. Plus proximity-based confluence.
            volume_confirmation: Volume ratio on break bar vs average.
            context_alignment: Session and regime alignment. TRENDING regime
                boosts breakout conviction.
            risk_reward: Mapped from raw R:R ratio.
            mtf_confluence: From context dict.
        """
        # --- pattern_quality ---
        candle_range = bar["high"] - bar["low"]
        pattern = min(1.0, candle_range / atr) if atr > 0 else 0.3

        # --- level_confluence ---
        # Base score by level importance
        level_weights: dict[str, float] = {
            "onh": 0.8,
            "onl": 0.8,
            "pdh": 0.7,
            "pdc": 0.6,
            "or_high": 0.5,
            "or_low": 0.5,
        }
        confluence = level_weights.get(level_name, 0.5)

        # Boost for nearby levels (stacking)
        tick_tolerance = 2.0 * (atr * 0.1) if atr > 0 else 1.0
        nearby_count = sum(
            1 for _, lp in active_levels
            if lp != level_price and abs(lp - level_price) <= tick_tolerance
        )
        confluence = min(1.0, confluence + nearby_count * 0.15)

        # VWAP alignment bonus
        vwap = levels.get("vwap")
        if vwap is None:
            vwap_val = bar.get("vwap")
            if vwap_val is not None and pd.notna(vwap_val):
                vwap = float(vwap_val)
        if vwap is not None and abs(level_price - vwap) <= 0.5 * atr:
            confluence = min(1.0, confluence + 0.1)

        # --- volume_confirmation ---
        vol_ratio = float(bar["volume"]) / avg_vol if avg_vol > 0 else 1.0
        volume = min(1.0, vol_ratio / 2.0) if vol_ratio >= 1.0 else max(0.2, vol_ratio)

        # --- context_alignment ---
        ctx_score = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "LONDON_US_OVERLAP"):
            ctx_score += 0.2
        elif session in ("LONDON",):
            ctx_score += 0.1

        regime = context.get("regime", "")
        if regime == "TRENDING":
            ctx_score += 0.2  # breakouts thrive in trends
        elif regime == "RANGING":
            ctx_score -= 0.1  # breakouts more likely to fail in range
        ctx_score = max(0.0, min(1.0, ctx_score))

        # --- risk_reward ---
        rr_score = min(1.0, rr / 3.0)

        # --- mtf_confluence ---
        mtf_mapping: dict[str, float] = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }
        mtf_val = mtf_mapping.get(
            context.get("mtf_confluence", "WEAK"), 0.4,
        )

        return {
            "pattern_quality": round(pattern, 4),
            "level_confluence": round(confluence, 4),
            "volume_confirmation": round(volume, 4),
            "context_alignment": round(ctx_score, 4),
            "risk_reward": round(rr_score, 4),
            "mtf_confluence": round(mtf_val, 4),
        }

    # ------------------------------------------------------------------
    # Debug helper
    # ------------------------------------------------------------------

    def _debug(self, msg: str) -> None:
        """Log a debug message when debug_mode is enabled."""
        if self.debug_mode:
            logger.debug("[LevelBreakSetup] %s", msg)
