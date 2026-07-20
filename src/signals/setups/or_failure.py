"""Opening Range Failure setup detector.

Detects when an Opening Range breakout FAILS and price reverses to break
the opposite side of the OR. This is a double-trap pattern: participants
who entered on the initial breakout are trapped, and their forced exits
fuel the move in the opposite direction.

Detection logic:
1. Calculate Opening Range (first N minutes of RTH): or_high, or_low.
2. After OR closes, scan for this exact sequence:
   a. FIRST BREAK: price closes above or_high (or below or_low).
   b. FAILURE: within the next 3-8 bars, price closes back inside the OR.
   c. SECOND BREAK: price then closes beyond the OPPOSITE side of the OR.
3. Volume filter: volume on the second break bar must be >= volume on the
   first break bar.
4. Signal direction is the direction of the SECOND break (opposite of first).
5. Stop: beyond the extreme of the failed first breakout + 0.3 ATR buffer.
6. Target: 1x OR range from the second break point.
"""

from __future__ import annotations

import logging
from datetime import datetime, time
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)


class ORFailureSetup(Setup):
    """Opening Range Failure detector.

    Scans for the pattern where an initial OR breakout fails and price
    reverses through the opposite side of the opening range. This traps
    breakout traders on the wrong side and generates a high-conviction
    signal in the opposite direction.
    """

    def __init__(
        self,
        or_minutes: int = 15,
        min_volume_ratio: float = 1.2,
        min_failure_bars: int = 3,
        max_failure_bars: int = 8,
        stop_buffer_atr: float = 0.3,
        target_or_multiple: float = 1.0,
    ) -> None:
        """Initialize OR Failure setup.

        Args:
            or_minutes: Opening range duration in minutes from RTH open.
            min_volume_ratio: Second break volume must be >= first break
                volume * this ratio. Acts as a floor; the raw ratio is used
                for scoring when it exceeds this threshold.
            min_failure_bars: Minimum bars after first break before failure
                can be detected (filters out single-bar wicks).
            max_failure_bars: Maximum bars after first break for the price
                to return inside the OR. Beyond this the pattern is stale.
            stop_buffer_atr: ATR multiple added beyond the failed breakout
                extreme for the stop placement.
            target_or_multiple: Target distance expressed as a multiple of
                the OR range, measured from the second break entry price.
        """
        self.or_minutes = or_minutes
        self.min_volume_ratio = min_volume_ratio
        self.min_failure_bars = min_failure_bars
        self.max_failure_bars = max_failure_bars
        self.stop_buffer_atr = stop_buffer_atr
        self.target_or_multiple = target_or_multiple

    @property
    def name(self) -> SetupType:
        return SetupType.OR_FAILURE

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for OR Failure setups in today's data.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Must contain
                'atr' column. Should span at least the OR period + subsequent
                bars for the full session.
            levels: Key levels dict. May include pre-computed 'or_high' and
                'or_low'. Also used for confluence scoring (pdh, pdl, pdc,
                onh, onl, vwap, etc.).
            context: Must include 'instrument' (str). Optional: 'session',
                'regime', 'calendar_events', 'rth_start', 'mtf_confluence'.

        Returns:
            List of Signal objects for detected OR Failure setups. At most
            one signal is returned per scan (the first valid pattern).
        """
        instrument = context.get("instrument", "ES")
        rth_start_str = context.get("rth_start", "09:30")
        rth_start = time(*[int(x) for x in rth_start_str.split(":")])

        if data.empty or not isinstance(data.index, pd.DatetimeIndex):
            return []

        today_data = data[data.index.time >= rth_start]
        if today_data.empty:
            return []

        # --- Resolve OR high / low ---
        or_high = levels.get("or_high")
        or_low = levels.get("or_low")

        if or_high is None or or_low is None:
            or_high, or_low = self._calculate_or(today_data, rth_start)
            if or_high is None:
                return []

        or_range = or_high - or_low
        if or_range <= 0:
            return []

        # --- ATR ---
        current_atr = self._current_atr(data)

        # --- Post-OR bars ---
        or_end = self._or_end_time(rth_start)
        post_or = today_data[today_data.index.time >= or_end]
        if post_or.empty:
            return []

        # --- State machine: detect First Break -> Failure -> Second Break ---
        return self._detect_pattern(
            post_or=post_or,
            or_high=or_high,
            or_low=or_low,
            or_range=or_range,
            current_atr=current_atr,
            instrument=instrument,
            levels=levels,
            context=context,
        )

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "or_minutes": self.or_minutes,
            "min_volume_ratio": self.min_volume_ratio,
            "min_failure_bars": self.min_failure_bars,
            "max_failure_bars": self.max_failure_bars,
            "stop_buffer_atr": self.stop_buffer_atr,
            "target_or_multiple": self.target_or_multiple,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_pattern(
        self,
        post_or: pd.DataFrame,
        or_high: float,
        or_low: float,
        or_range: float,
        current_atr: float | None,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Walk post-OR bars and detect the three-phase failure pattern.

        The state machine tracks:
        1. FIRST_BREAK: close outside the OR.
        2. FAILURE: price returns inside the OR within 3-8 bars.
        3. SECOND_BREAK: close beyond the opposite OR boundary.

        Returns at most one signal (the first complete pattern found).
        """
        first_break_direction: str | None = None  # "UP" or "DOWN"
        first_break_idx: int | None = None
        first_break_volume: float = 0.0
        first_break_extreme: float = 0.0
        failure_detected: bool = False

        bar_indices = list(range(len(post_or)))

        for i in bar_indices:
            bar = post_or.iloc[i]
            ts = post_or.index[i]

            # --- Phase 1: looking for first break ---
            if first_break_direction is None:
                if bar["close"] > or_high:
                    first_break_direction = "UP"
                    first_break_idx = i
                    first_break_volume = float(bar["volume"])
                    first_break_extreme = float(bar["high"])
                    continue
                if bar["close"] < or_low:
                    first_break_direction = "DOWN"
                    first_break_idx = i
                    first_break_volume = float(bar["volume"])
                    first_break_extreme = float(bar["low"])
                    continue
                continue

            bars_since_break = i - first_break_idx  # type: ignore[operator]

            # --- Track the most extreme point of the failed breakout ---
            if not failure_detected:
                if first_break_direction == "UP":
                    first_break_extreme = max(first_break_extreme, float(bar["high"]))
                else:
                    first_break_extreme = min(first_break_extreme, float(bar["low"]))

            # --- Phase 2: looking for failure (return inside OR) ---
            if not failure_detected:
                # Too early for failure
                if bars_since_break < self.min_failure_bars:
                    continue

                # Pattern expired — reset and keep scanning
                if bars_since_break > self.max_failure_bars:
                    first_break_direction = None
                    first_break_idx = None
                    first_break_volume = 0.0
                    first_break_extreme = 0.0
                    # Re-evaluate this bar as a potential new first break
                    if bar["close"] > or_high:
                        first_break_direction = "UP"
                        first_break_idx = i
                        first_break_volume = float(bar["volume"])
                        first_break_extreme = float(bar["high"])
                    elif bar["close"] < or_low:
                        first_break_direction = "DOWN"
                        first_break_idx = i
                        first_break_volume = float(bar["volume"])
                        first_break_extreme = float(bar["low"])
                    continue

                # Check if price has returned inside the OR
                if first_break_direction == "UP" and bar["close"] <= or_high:
                    failure_detected = True
                    continue
                elif first_break_direction == "DOWN" and bar["close"] >= or_low:
                    failure_detected = True
                    continue
                continue

            # --- Phase 3: looking for second break (opposite side) ---
            if first_break_direction == "UP" and bar["close"] < or_low:
                # Second break is DOWN -> signal is SHORT
                second_break_volume = float(bar["volume"])
                if second_break_volume < first_break_volume * self.min_volume_ratio:
                    logger.debug(
                        "OR Failure: second break volume %.0f < %.1f * first break %.0f — skipping",
                        second_break_volume,
                        self.min_volume_ratio,
                        first_break_volume,
                    )
                    # Pattern invalidated, reset
                    first_break_direction = None
                    first_break_idx = None
                    failure_detected = False
                    continue

                signal = self._build_signal(
                    timestamp=ts,
                    instrument=instrument,
                    direction=Direction.SHORT,
                    entry=float(bar["close"]),
                    or_high=or_high,
                    or_low=or_low,
                    or_range=or_range,
                    first_break_direction="UP",
                    first_break_extreme=first_break_extreme,
                    first_break_volume=first_break_volume,
                    second_break_volume=second_break_volume,
                    bars_to_failure=bars_since_break,
                    atr=current_atr,
                    levels=levels,
                    context=context,
                )
                return [signal]

            elif first_break_direction == "DOWN" and bar["close"] > or_high:
                # Second break is UP -> signal is LONG
                second_break_volume = float(bar["volume"])
                if second_break_volume < first_break_volume * self.min_volume_ratio:
                    logger.debug(
                        "OR Failure: second break volume %.0f < %.1f * first break %.0f — skipping",
                        second_break_volume,
                        self.min_volume_ratio,
                        first_break_volume,
                    )
                    first_break_direction = None
                    first_break_idx = None
                    failure_detected = False
                    continue

                signal = self._build_signal(
                    timestamp=ts,
                    instrument=instrument,
                    direction=Direction.LONG,
                    entry=float(bar["close"]),
                    or_high=or_high,
                    or_low=or_low,
                    or_range=or_range,
                    first_break_direction="DOWN",
                    first_break_extreme=first_break_extreme,
                    first_break_volume=first_break_volume,
                    second_break_volume=second_break_volume,
                    bars_to_failure=bars_since_break,
                    atr=current_atr,
                    levels=levels,
                    context=context,
                )
                return [signal]

        return []

    def _build_signal(
        self,
        timestamp: datetime,
        instrument: str,
        direction: Direction,
        entry: float,
        or_high: float,
        or_low: float,
        or_range: float,
        first_break_direction: str,
        first_break_extreme: float,
        first_break_volume: float,
        second_break_volume: float,
        bars_to_failure: int,
        atr: float | None,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal:
        """Build a fully-scored Signal for an OR Failure pattern.

        Args:
            timestamp: Bar timestamp of the second break.
            instrument: Contract symbol.
            direction: Direction of the SECOND break (trade direction).
            entry: Close price of the second break bar.
            or_high: Opening range high.
            or_low: Opening range low.
            or_range: or_high - or_low.
            first_break_direction: "UP" or "DOWN" (the failed break).
            first_break_extreme: High (if UP) or low (if DOWN) of the
                failed breakout move.
            first_break_volume: Volume on the first break bar.
            second_break_volume: Volume on the second break bar.
            bars_to_failure: Number of bars from first break to the point
                where the second break occurred.
            atr: Current ATR value (may be None).
            levels: Key levels for confluence scoring.
            context: Full context dict.

        Returns:
            A fully populated Signal dataclass instance.
        """
        atr_buffer = (atr * self.stop_buffer_atr) if atr else 0.0

        # Stop: beyond the failed breakout extreme + ATR buffer
        if direction == Direction.LONG:
            # First break was DOWN; stop goes below the failed downside extreme
            stop = first_break_extreme - atr_buffer
            target = entry + (or_range * self.target_or_multiple)
        else:
            # First break was UP; stop goes above the failed upside extreme
            stop = first_break_extreme + atr_buffer
            target = entry - (or_range * self.target_or_multiple)

        risk = abs(entry - stop)
        reward = abs(target - entry)
        rr = reward / risk if risk > 0 else 0.0

        volume_ratio = (
            second_break_volume / first_break_volume
            if first_break_volume > 0
            else 0.0
        )

        # --- Scoring ---
        pattern_score = self._score_pattern(bars_to_failure)
        confluence_score = self._score_confluence(
            or_high if direction == Direction.LONG else or_low,
            levels,
            atr,
        )
        volume_score = self._score_volume(volume_ratio)
        context_score = self._score_context(context)
        rr_score = min(1.0, rr / 3.0)
        mtf_score = self._score_mtf(context)

        # --- Notes ---
        dir_label = "LONG" if direction == Direction.LONG else "SHORT"
        first_dir_label = "above" if first_break_direction == "UP" else "below"
        first_boundary = "OR high" if first_break_direction == "UP" else "OR low"
        second_dir_label = "above" if direction == Direction.LONG else "below"
        second_boundary = "OR high" if direction == Direction.LONG else "OR low"
        regime = context.get("regime", "unknown")

        notes = (
            f"Opening Range Failure {dir_label} — "
            f"OR was {or_low:.2f}-{or_high:.2f}. "
            f"Price broke {first_dir_label} {first_boundary} to {first_break_extreme:.2f}, "
            f"then reversed and broke {second_dir_label} {second_boundary} "
            f"with {volume_ratio:.1f}x the breakout volume. "
            f"Double trap — "
            f"{'longs' if first_break_direction == 'UP' else 'shorts'} "
            f"from the false break are trapped. "
            f"Entry {entry:.2f} → Stop {stop:.2f} → Target {target:.2f} "
            f"(R:R {rr:.1f}). Regime: {regime}"
        )

        return Signal(
            timestamp=timestamp,
            instrument=instrument,
            setup_type=SetupType.OR_FAILURE,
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
                "mtf_confluence": mtf_score,
            },
            context=context,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    def _score_pattern(self, bars_to_failure: int) -> float:
        """Score pattern quality based on how quickly the first break failed.

        A faster failure (fewer bars) indicates a more decisive trap, which
        is higher conviction. The sweet spot is 3-5 bars. Beyond 6 bars the
        pattern weakens because breakout traders may have already exited.
        """
        if bars_to_failure <= 3:
            return 1.0
        if bars_to_failure <= 5:
            return 0.8
        if bars_to_failure <= 6:
            return 0.6
        return 0.4  # 7-8 bars, still valid but weaker

    def _score_confluence(
        self,
        price: float,
        levels: dict[str, float],
        atr: float | None,
    ) -> float:
        """Score how many key levels sit near the OR boundary being traded.

        Each confluent level within 0.5 ATR adds 0.25 to the score
        (capped at 1.0 = four or more confluent levels).
        """
        if atr is None or atr <= 0:
            return 0.5
        threshold = 0.5 * atr
        confluent = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "vwap"):
            level_val = levels.get(key)
            if level_val is not None and abs(price - level_val) <= threshold:
                confluent += 1
        return min(1.0, confluent * 0.25)

    def _score_volume(self, volume_ratio: float) -> float:
        """Score volume confirmation from the second-to-first break ratio.

        A ratio of 1.0 is the floor (just matched). Higher ratios indicate
        stronger conviction on the reversal side. A ratio >= 2.0 earns a
        perfect score.
        """
        if volume_ratio < 1.0:
            return 0.0
        return min(1.0, (volume_ratio - 1.0) / 1.0)

    def _score_context(self, context: dict[str, Any]) -> float:
        """Score contextual alignment (session, regime, calendar).

        OR failures are highest conviction in RANGING regimes (breakouts
        are expected to fail) and during the NY open session.
        """
        score = 0.5
        session = context.get("session", "")
        if session == "NY_OPEN":
            score += 0.2
        regime = context.get("regime", "")
        if regime in ("RANGING", "CHOPPY"):
            score += 0.2
        calendar_events = context.get("calendar_events", [])
        if not calendar_events:
            score += 0.1
        return min(1.0, score)

    def _score_mtf(self, context: dict[str, Any]) -> float:
        """Map multi-timeframe confluence from context to a 0-1 score."""
        mapping = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }
        return mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

    # ------------------------------------------------------------------
    # OR calculation helpers (shared logic with ORBSetup)
    # ------------------------------------------------------------------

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
        """Calculate OR end time from RTH start + or_minutes."""
        start_minutes = rth_start.hour * 60 + rth_start.minute
        end_minutes = start_minutes + self.or_minutes
        return time(end_minutes // 60, end_minutes % 60)

    def _current_atr(self, data: pd.DataFrame) -> float | None:
        """Extract the most recent ATR value from the data."""
        if "atr" not in data.columns:
            return None
        atr_values = data["atr"].dropna()
        if atr_values.empty:
            return None
        return float(atr_values.iloc[-1])
