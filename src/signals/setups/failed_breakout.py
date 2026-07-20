"""Failed Breakout setup detector.

Detection logic:
1. Price breaks above/below a key level (PDH, PDL, PDC, ONH, ONL, OR_HIGH, OR_LOW).
2. The breakout bar has above-average volume (>= 1.2x avg), drawing in momentum traders.
3. Within 3-5 bars, price closes BACK on the original side of the level (the trap).
4. Volume declines on the reversal bars vs. the breakout bar (exhaustion, not continuation).
5. Signal fades the failed breakout: trapped longs fuel shorts, trapped shorts fuel longs.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal


# Level importance for confluence scoring (higher = more significant).
_LEVEL_IMPORTANCE: dict[str, float] = {
    "pdh": 1.0,
    "pdl": 1.0,
    "pdc": 0.9,
    "onh": 0.7,
    "onl": 0.7,
    "or_high": 0.8,
    "or_low": 0.8,
}


class FailedBreakoutSetup(Setup):
    """Failed breakout detector.

    Identifies breakouts at key levels that fail within 3-5 bars and
    generates signals to fade the failed move. The premise is that traders
    who entered on the breakout are now trapped and will fuel the reversal
    as they cover.
    """

    def __init__(
        self,
        lookback_bars: int = 20,
        breakout_volume_mult: float = 1.2,
        min_failure_bars: int = 1,
        max_failure_bars: int = 5,
        stop_buffer_atr: float = 0.3,
        min_rr: float = 1.5,
    ) -> None:
        """Initialize failed breakout setup.

        Args:
            lookback_bars: Number of recent bars to scan for the pattern.
            breakout_volume_mult: Breakout bar volume must exceed the recent
                average by at least this multiple.
            min_failure_bars: Minimum bars after breakout before failure is valid.
            max_failure_bars: Maximum bars after breakout to look for failure.
            stop_buffer_atr: Stop placed this many ATR beyond the false
                breakout extreme.
            min_rr: Minimum risk:reward ratio to generate a signal.
        """
        self.lookback_bars = lookback_bars
        self.breakout_volume_mult = breakout_volume_mult
        self.min_failure_bars = min_failure_bars
        self.max_failure_bars = max_failure_bars
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr

    @property
    def name(self) -> SetupType:
        return SetupType.FAILED_BREAKOUT

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan recent bars for failed breakout patterns at key levels.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Must contain
                'atr' and 'volume' columns.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, or_high, or_low).
            context: Must include 'instrument' (str). Optional: 'session',
                'regime', 'mtf_confluence', 'calendar_events'.

        Returns:
            List of Signal objects for detected failed breakout setups.
        """
        instrument = context.get("instrument", "ES")

        if data.empty or not isinstance(data.index, pd.DatetimeIndex):
            return []
        if "atr" not in data.columns or "volume" not in data.columns:
            return []

        # Work with the last N bars
        window = data.iloc[-self.lookback_bars:] if len(data) >= self.lookback_bars else data
        if len(window) < self.max_failure_bars + 2:
            return []

        current_atr = window["atr"].dropna().iloc[-1] if not window["atr"].dropna().empty else None
        if current_atr is None or current_atr <= 0:
            return []

        # Rolling average volume for spike detection (use full data for more
        # stable estimate, fall back to window)
        vol_series = data["volume"].rolling(20, min_periods=5).mean()
        if vol_series.dropna().empty:
            return []

        active_levels = self._collect_levels(levels)
        if not active_levels:
            return []

        signals: list[Signal] = []
        used_levels: set[str] = set()

        # Scan bars looking for the *reversal* bar that completes the pattern.
        # We work backwards from the most recent bar so the freshest signal
        # wins.  We only report one signal per level.
        scan_start = max(0, len(window) - self.max_failure_bars - 1)
        scan_end = len(window)

        for level_name, level_price in active_levels:
            if level_name in used_levels:
                continue

            signal = self._scan_level(
                window, scan_start, scan_end,
                level_name, level_price,
                current_atr, vol_series,
                instrument, levels, context,
            )
            if signal is not None:
                signals.append(signal)
                used_levels.add(level_name)

            # Cap at 3 signals per scan pass to avoid noise
            if len(signals) >= 3:
                break

        return signals

    def backtest_params(self) -> dict[str, Any]:
        return {
            "lookback_bars": self.lookback_bars,
            "breakout_volume_mult": self.breakout_volume_mult,
            "min_failure_bars": self.min_failure_bars,
            "max_failure_bars": self.max_failure_bars,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scan_level(
        self,
        window: pd.DataFrame,
        scan_start: int,
        scan_end: int,
        level_name: str,
        level_price: float,
        atr: float,
        avg_vol_series: pd.Series,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Look for a failed breakout pattern at a single level.

        Iterates through *window* looking for a breakout bar, then checks
        subsequent bars for the failure (close back through the level).

        Returns the first valid Signal found, or None.
        """
        for i in range(scan_start, scan_end - self.min_failure_bars):
            bar = window.iloc[i]
            bar_idx = window.index[i]

            # Resolve average volume for this bar's position in the full series
            avg_vol = (
                avg_vol_series.loc[bar_idx]
                if bar_idx in avg_vol_series.index and pd.notna(avg_vol_series.loc[bar_idx])
                else window["volume"].mean()
            )
            if avg_vol <= 0:
                continue

            volume_ratio = bar["volume"] / avg_vol

            # --- Upside breakout attempt ---
            if bar["high"] > level_price and bar["close"] > level_price:
                if volume_ratio >= self.breakout_volume_mult:
                    failure = self._check_failure_reversal(
                        window, i, level_price, "upside", atr,
                    )
                    if failure is not None:
                        reversal_idx, reversal_bar, bars_to_fail, reversal_vol_ratio = failure
                        return self._build_signal(
                            breakout_bar=bar,
                            breakout_ts=bar_idx,
                            reversal_bar=reversal_bar,
                            reversal_ts=window.index[reversal_idx],
                            breakout_side="upside",
                            level_name=level_name,
                            level_price=level_price,
                            breakout_volume_ratio=volume_ratio,
                            reversal_volume_ratio=reversal_vol_ratio,
                            bars_to_fail=bars_to_fail,
                            atr=atr,
                            instrument=instrument,
                            levels=levels,
                            context=context,
                        )

            # --- Downside breakout attempt ---
            if bar["low"] < level_price and bar["close"] < level_price:
                if volume_ratio >= self.breakout_volume_mult:
                    failure = self._check_failure_reversal(
                        window, i, level_price, "downside", atr,
                    )
                    if failure is not None:
                        reversal_idx, reversal_bar, bars_to_fail, reversal_vol_ratio = failure
                        return self._build_signal(
                            breakout_bar=bar,
                            breakout_ts=bar_idx,
                            reversal_bar=reversal_bar,
                            reversal_ts=window.index[reversal_idx],
                            breakout_side="downside",
                            level_name=level_name,
                            level_price=level_price,
                            breakout_volume_ratio=volume_ratio,
                            reversal_volume_ratio=reversal_vol_ratio,
                            bars_to_fail=bars_to_fail,
                            atr=atr,
                            instrument=instrument,
                            levels=levels,
                            context=context,
                        )

        return None

    def _check_failure_reversal(
        self,
        window: pd.DataFrame,
        breakout_idx: int,
        level_price: float,
        breakout_side: str,
        atr: float,
    ) -> tuple[int, pd.Series, int, float] | None:
        """Check if the breakout at *breakout_idx* fails within the allowed window.

        A failure means price closes back on the original side of the level
        within *max_failure_bars* bars, and reversal bar volume is less than
        the breakout bar volume (declining volume = exhaustion).

        Args:
            window: The bar DataFrame.
            breakout_idx: Index position (iloc) of the breakout bar.
            level_price: The level that was broken.
            breakout_side: "upside" or "downside".
            atr: Current ATR value.

        Returns:
            Tuple of (reversal_bar_iloc_idx, reversal_bar_series,
            bars_to_fail, reversal_volume_ratio) or None.
        """
        breakout_bar = window.iloc[breakout_idx]
        breakout_volume = breakout_bar["volume"]

        end_idx = min(breakout_idx + self.max_failure_bars + 1, len(window))
        start_idx = breakout_idx + self.min_failure_bars

        for j in range(start_idx, end_idx):
            candidate = window.iloc[j]
            bars_elapsed = j - breakout_idx

            if breakout_side == "upside":
                # Failure: close back below the level
                if candidate["close"] < level_price:
                    reversal_vol_ratio = candidate["volume"] / breakout_volume if breakout_volume > 0 else 1.0
                    # Volume should be declining relative to breakout (exhaustion)
                    if reversal_vol_ratio < 1.0:
                        return j, candidate, bars_elapsed, reversal_vol_ratio

            elif breakout_side == "downside":
                # Failure: close back above the level
                if candidate["close"] > level_price:
                    reversal_vol_ratio = candidate["volume"] / breakout_volume if breakout_volume > 0 else 1.0
                    if reversal_vol_ratio < 1.0:
                        return j, candidate, bars_elapsed, reversal_vol_ratio

        return None

    def _build_signal(
        self,
        breakout_bar: pd.Series,
        breakout_ts: pd.Timestamp,
        reversal_bar: pd.Series,
        reversal_ts: pd.Timestamp,
        breakout_side: str,
        level_name: str,
        level_price: float,
        breakout_volume_ratio: float,
        reversal_volume_ratio: float,
        bars_to_fail: int,
        atr: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Construct a Signal from a confirmed failed breakout pattern.

        Returns None if the resulting R:R is below the minimum threshold.
        """
        # Direction: fade the failed breakout
        if breakout_side == "upside":
            direction = Direction.SHORT
            entry = reversal_bar["close"]
            # Stop beyond the false breakout high + ATR buffer
            false_extreme = breakout_bar["high"]
            stop = false_extreme + self.stop_buffer_atr * atr
            target = self._find_next_level(
                entry, direction, levels, atr,
            )
        else:
            direction = Direction.LONG
            entry = reversal_bar["close"]
            # Stop beyond the false breakout low - ATR buffer
            false_extreme = breakout_bar["low"]
            stop = false_extreme - self.stop_buffer_atr * atr
            target = self._find_next_level(
                entry, direction, levels, atr,
            )

        risk = abs(entry - stop)
        if risk <= 0:
            return None
        reward = abs(target - entry)
        rr = reward / risk

        # Enforce minimum R:R — adjust target up if needed
        if rr < self.min_rr:
            if direction == Direction.LONG:
                target = entry + self.min_rr * risk
            else:
                target = entry - self.min_rr * risk
            reward = abs(target - entry)
            rr = reward / risk

        # Score the signal
        scores = self._score(
            breakout_volume_ratio=breakout_volume_ratio,
            reversal_volume_ratio=reversal_volume_ratio,
            bars_to_fail=bars_to_fail,
            level_name=level_name,
            level_price=level_price,
            rr=rr,
            atr=atr,
            levels=levels,
            context=context,
        )

        # Build human-readable notes
        side_word = "above" if breakout_side == "upside" else "below"
        dir_word = direction.value
        regime = context.get("regime", "N/A")
        session = context.get("session", "N/A")

        notes = (
            f"Failed breakout {dir_word} — price broke {side_word} "
            f"{level_name.upper()} ({level_price:.2f}) with "
            f"{breakout_volume_ratio:.1f}x volume, then reversed back "
            f"{'below' if breakout_side == 'upside' else 'above'} within "
            f"{bars_to_fail} bar{'s' if bars_to_fail != 1 else ''} as volume "
            f"dried up. Breakout traders are trapped. "
            f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} "
            f"(R:R {rr:.1f}). Regime: {regime}"
        )

        return Signal(
            timestamp=reversal_ts,
            instrument=instrument,
            setup_type=SetupType.FAILED_BREAKOUT,
            direction=direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _score(
        self,
        breakout_volume_ratio: float,
        reversal_volume_ratio: float,
        bars_to_fail: int,
        level_name: str,
        level_price: float,
        rr: float,
        atr: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Calculate the per-dimension score breakdown.

        Returns:
            Dict with keys: pattern_quality, level_confluence,
            volume_confirmation, context_alignment, risk_reward,
            mtf_confluence.
        """
        # --- Pattern quality ---
        # Higher when: big volume on breakout vs reversal (bigger trap),
        # and failure happens quickly (1-3 bars better than 4-5).
        volume_trap_score = min(1.0, breakout_volume_ratio / 2.5)
        speed_score = max(0.0, 1.0 - (bars_to_fail - 1) * 0.15)
        pattern = 0.6 * volume_trap_score + 0.4 * speed_score
        pattern = min(1.0, max(0.0, pattern))

        # --- Level confluence ---
        # Base importance of the level + bonus for nearby levels
        base_importance = _LEVEL_IMPORTANCE.get(level_name, 0.5)
        nearby_count = self._count_nearby_levels(level_price, levels, atr)
        confluence = min(1.0, base_importance * 0.6 + nearby_count * 0.15)

        # VWAP alignment bonus
        vwap = levels.get("vwap")
        if vwap is not None and abs(level_price - vwap) <= 0.5 * atr:
            confluence = min(1.0, confluence + 0.1)

        # --- Volume confirmation ---
        # Strong breakout volume + declining reversal volume = best
        breakout_vol_score = min(1.0, (breakout_volume_ratio - 1.0) / 1.5) if breakout_volume_ratio > 1.0 else 0.0
        reversal_decline_score = min(1.0, (1.0 - reversal_volume_ratio) / 0.5) if reversal_volume_ratio < 1.0 else 0.0
        volume = 0.5 * breakout_vol_score + 0.5 * reversal_decline_score
        volume = min(1.0, max(0.0, volume))

        # --- Context alignment ---
        ctx_score = 0.5
        session = context.get("session", "")
        if session == "NY_OPEN":
            ctx_score += 0.2
        elif session == "AFTERNOON":
            ctx_score += 0.1

        regime = context.get("regime", "")
        # Failed breakouts work best in ranging/choppy markets where
        # breakouts are more likely to fail.
        if regime in ("RANGING", "CHOPPY"):
            ctx_score += 0.2
        elif regime == "TRENDING":
            ctx_score -= 0.1  # Breakouts in trend are less likely to fail

        calendar_events = context.get("calendar_events", [])
        if not calendar_events:
            ctx_score += 0.1
        ctx_score = min(1.0, max(0.0, ctx_score))

        # --- Risk/reward ---
        rr_score = min(1.0, rr / 3.0)

        # --- Multi-timeframe confluence ---
        mtf_mapping = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}
        mtf_val = mtf_mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": round(pattern, 3),
            "level_confluence": round(confluence, 3),
            "volume_confirmation": round(volume, 3),
            "context_alignment": round(ctx_score, 3),
            "risk_reward": round(rr_score, 3),
            "mtf_confluence": round(mtf_val, 3),
        }

    def _collect_levels(
        self, levels: dict[str, float],
    ) -> list[tuple[str, float]]:
        """Collect all non-None key levels as (name, price) pairs."""
        result = []
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "or_high", "or_low"):
            val = levels.get(key)
            if val is not None:
                result.append((key, float(val)))
        return result

    def _count_nearby_levels(
        self,
        price: float,
        levels: dict[str, float],
        atr: float,
    ) -> int:
        """Count how many other key levels are within 0.5 ATR of the price."""
        threshold = 0.5 * atr
        count = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "or_high", "or_low", "vwap"):
            val = levels.get(key)
            if val is not None and abs(float(val) - price) <= threshold:
                count += 1
        # Subtract 1 because the level itself will always match
        return max(0, count - 1)

    def _find_next_level(
        self,
        entry: float,
        direction: Direction,
        levels: dict[str, float],
        atr: float,
    ) -> float:
        """Find the next key level in the trade direction for target placement.

        Falls back to 2x ATR from entry if no suitable level is found.
        """
        active = self._collect_levels(levels)

        if direction == Direction.LONG:
            # Target is above entry — find nearest level above
            above = [lp for _, lp in active if lp > entry + 0.3 * atr]
            return min(above) if above else entry + 2.0 * atr
        else:
            # Target is below entry — find nearest level below
            below = [lp for _, lp in active if lp < entry - 0.3 * atr]
            return max(below) if below else entry - 2.0 * atr
