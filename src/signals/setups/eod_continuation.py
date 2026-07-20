"""EOD Continuation setup — power hour trend continuation.

Trades pullbacks to the 9 EMA during power hour (2:00-3:30 PM ET) on
confirmed trend days.  The thesis is that strong directional days tend to
accelerate into the close as MOC (market-on-close) imbalances and portfolio
rebalancing flows pile on.  The pullback to the 9 EMA gives a low-risk entry
to ride the final push.

Detection logic:
1. Time gate: only active between window_start (14:00) and window_end (15:30) ET.
2. Trend confirmation (all must pass):
   a. Current price well above/below the RTH open.
   b. Today's range >= min_daily_range_atr * ATR(14) daily.
   c. 9 EMA vs 21 EMA alignment on the 5-min chart.
3. Pullback to 9 EMA:
   a. Recent bar (within last 3) touched or came within 2 pts of 9 EMA.
   b. No close on the wrong side of the 9 EMA.
4. Signal:
   - Entry: close of the bar that holds the 9 EMA.
   - Stop: beyond pullback extreme minus 0.3 ATR buffer.
   - Target: recent swing high/low as proxy for a time-based 3:45 PM exit.
   - Position size note: use 75 % of normal size (power hour trade).
"""

from __future__ import annotations

import logging
from datetime import time
from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Regime, Setup, SetupType, Signal

logger = logging.getLogger(__name__)


class EODContinuationSetup(Setup):
    """Power-hour pullback continuation on confirmed trend days.

    Scans for clean pullbacks to the 9 EMA between 2:00 and 3:30 PM ET on
    days that have established a strong directional move.  Designed for
    reduced position size (75 % of normal) given the late-session timing.
    """

    def __init__(
        self,
        window_start: time = time(14, 0),
        window_end: time = time(16, 0),
        min_daily_range_atr: float = 0.5,
    ) -> None:
        """Initialize EOD continuation setup.

        Args:
            window_start: Earliest time (ET) to consider signals.
            window_end: Latest time (ET) to consider signals.
            min_daily_range_atr: Minimum today's range expressed as a
                multiple of ATR(14) daily.  Days with smaller range are
                not trending hard enough.
        """
        self.window_start = window_start
        self.window_end = window_end
        self.min_daily_range_atr = min_daily_range_atr

    # ------------------------------------------------------------------
    # Setup interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> SetupType:
        return SetupType.EOD_CONTINUATION

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for EOD continuation setups.

        Args:
            data: OHLCV DataFrame with at least ``ema_9``, ``ema_21``,
                and ``atr`` columns.  Index must be a timezone-aware
                ``DatetimeIndex``.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, vwap, ...).
            context: Must contain ``instrument`` (str).  Optional keys:
                ``regime``, ``rth_start``, ``atr_daily``,
                ``mtf_confluence``.

        Returns:
            List of Signal objects (0 or 1 element).
        """
        instrument: str = context.get("instrument", "ES")

        # --- prerequisite checks -----------------------------------------
        required_cols = {"ema_9", "ema_21", "atr"}
        if not required_cols.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        # Regime filter: only trade in TRENDING
        regime = context.get("regime")
        if regime is None and "regime" in data.columns:
            regime = data["regime"].iloc[-1]
        if regime in (
            Regime.RANGING.value,
            Regime.CHOPPY.value,
            Regime.RANGING,
            Regime.CHOPPY,
        ):
            return []

        # --- isolate RTH data for today ----------------------------------
        rth_start_str: str = context.get("rth_start", "09:30")
        rth_start = time(*[int(x) for x in rth_start_str.split(":")])
        rth_data = data[data.index.time >= rth_start]
        if len(rth_data) < 20:
            return []

        # --- time gate: last bar must be inside power-hour window --------
        last_bar_time = rth_data.index[-1].time()
        if last_bar_time < self.window_start or last_bar_time > self.window_end:
            return []

        # Narrow the scan window to bars inside power hour only
        power_hour = rth_data[
            (rth_data.index.time >= self.window_start)
            & (rth_data.index.time <= self.window_end)
        ]
        if power_hour.empty:
            return []

        # --- trend confirmation ------------------------------------------
        rth_open = float(rth_data.iloc[0]["open"])
        current_close = float(rth_data.iloc[-1]["close"])
        day_move = current_close - rth_open

        # ATR gate: today's range must be meaningful
        atr_daily = context.get("atr_daily")
        if atr_daily is None:
            # Fallback: use the intraday ATR column as a rough proxy
            atr_daily = float(rth_data["atr"].iloc[-1])
        atr_daily = float(atr_daily)
        if atr_daily <= 0:
            return []

        day_range = float(rth_data["high"].max() - rth_data["low"].min())
        if day_range < self.min_daily_range_atr * atr_daily:
            return []

        # Direction from the day's move
        if day_move > 0:
            direction = Direction.LONG
        elif day_move < 0:
            direction = Direction.SHORT
        else:
            return []

        # EMA alignment
        latest = rth_data.iloc[-1]
        ema_9 = float(latest["ema_9"])
        ema_21 = float(latest["ema_21"])

        if direction == Direction.LONG and ema_9 <= ema_21:
            return []
        if direction == Direction.SHORT and ema_9 >= ema_21:
            return []

        # --- pullback detection ------------------------------------------
        signal = self._detect_pullback(
            power_hour, rth_data, direction, instrument,
            ema_9, atr_daily, rth_open, day_move, levels, context,
        )
        if signal is not None:
            return [signal]

        return []

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters."""
        return {
            "window_start": self.window_start.isoformat(),
            "window_end": self.window_end.isoformat(),
            "min_daily_range_atr": self.min_daily_range_atr,
            "position_size_pct": 0.75,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_pullback(
        self,
        power_hour: pd.DataFrame,
        rth_data: pd.DataFrame,
        direction: Direction,
        instrument: str,
        ema_9: float,
        atr_daily: float,
        rth_open: float,
        day_move: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Look for a pullback to the 9 EMA within the power-hour window.

        Scans the most recent bars (up to 3) for a touch of / approach to
        the 9 EMA that held, then builds a Signal if found.
        """
        EMA_PROXIMITY_PTS = 2.0  # within 2 points of 9 EMA
        LOOKBACK = min(3, len(power_hour))

        # We scan backwards from the latest bar
        for offset in range(LOOKBACK):
            idx = len(power_hour) - 1 - offset
            bar = power_hour.iloc[idx]
            bar_ema_9 = float(bar["ema_9"])
            bar_atr = float(bar["atr"]) if bar["atr"] > 0 else atr_daily

            if direction == Direction.LONG:
                touched = float(bar["low"]) <= bar_ema_9 + EMA_PROXIMITY_PTS
                held = float(bar["close"]) >= bar_ema_9
            else:
                touched = float(bar["high"]) >= bar_ema_9 - EMA_PROXIMITY_PTS
                held = float(bar["close"]) <= bar_ema_9

            if not (touched and held):
                continue

            # Verify no close on the wrong side across the recent pullback bars
            if not self._pullback_integrity(power_hour, idx, direction):
                continue

            # --- build the signal ----------------------------------------
            entry = float(bar["close"])
            atr_val = bar_atr

            # Stop: beyond pullback extreme with 0.3 ATR buffer
            pb_slice = power_hour.iloc[max(0, idx - 2) : idx + 1]
            if direction == Direction.LONG:
                pb_low = float(pb_slice["low"].min())
                stop = pb_low - 0.3 * atr_val
                # Target: recent swing high or 1.5R, whichever is further
                swing_high = float(rth_data["high"].max())
                target_by_swing = swing_high
                target_by_rr = entry + 1.5 * (entry - stop)
                target = max(target_by_swing, target_by_rr)
                risk = entry - stop
            else:
                pb_high = float(pb_slice["high"].max())
                stop = pb_high + 0.3 * atr_val
                swing_low = float(rth_data["low"].min())
                target_by_swing = swing_low
                target_by_rr = entry - 1.5 * (stop - entry)
                target = min(target_by_swing, target_by_rr)
                risk = stop - entry

            if risk <= 0:
                continue

            reward = abs(target - entry)
            rr = round(reward / risk, 2) if risk > 0 else 0.0
            if rr < 1.0:
                continue  # not worth the late-session risk

            # --- scoring -------------------------------------------------
            scores = self._score(
                bar, power_hour, rth_data, direction, ema_9, atr_val,
                rr, day_move, rth_open, levels, context,
            )

            # --- human-readable notes ------------------------------------
            dir_label = "LONG" if direction == Direction.LONG else "SHORT"
            pct_move = abs(day_move / rth_open) * 100 if rth_open else 0.0
            sign = "+" if day_move > 0 else "-"

            notes = (
                f"EOD trend continuation {dir_label} — strong "
                f"{'uptrend' if direction == Direction.LONG else 'downtrend'} "
                f"all day ({sign}{pct_move:.1f}% since open). "
                f"Clean pullback to 9 EMA ({bar_ema_9:,.2f}) during power hour. "
                f"MOC imbalances likely to push "
                f"{'higher' if direction == Direction.LONG else 'lower'} "
                f"into close. Reduced position size (power hour trade). "
                f"Entry {entry:,.2f} → Stop {stop:,.2f} → "
                f"Target {target:,.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'TRENDING')}"
            )

            return Signal(
                timestamp=power_hour.index[idx],
                instrument=instrument,
                setup_type=SetupType.EOD_CONTINUATION,
                direction=direction,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context={**context, "position_size_pct": 0.75},
                notes=notes,
            )

        return None

    @staticmethod
    def _pullback_integrity(
        data: pd.DataFrame,
        hold_idx: int,
        direction: Direction,
    ) -> bool:
        """Verify no bar in the recent pullback closed on the wrong side of 9 EMA.

        Checks the bar at ``hold_idx`` and up to 2 preceding bars.

        Returns:
            True if the pullback is clean (all closes respected the 9 EMA).
        """
        start = max(0, hold_idx - 2)
        for i in range(start, hold_idx + 1):
            bar = data.iloc[i]
            if direction == Direction.LONG:
                if float(bar["close"]) < float(bar["ema_9"]):
                    return False
            else:
                if float(bar["close"]) > float(bar["ema_9"]):
                    return False
        return True

    def _score(
        self,
        bar: pd.Series,
        power_hour: pd.DataFrame,
        rth_data: pd.DataFrame,
        direction: Direction,
        ema_9: float,
        atr: float,
        rr: float,
        day_move: float,
        rth_open: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Build the score breakdown dict.

        Dimensions:
            pattern_quality   – cleanness of the pullback
            level_confluence  – proximity to key levels
            volume_confirmation – declining volume on pullback
            context_alignment – time-of-day (guaranteed power hour)
            risk_reward       – R:R quality
            mtf_confluence    – from context
        """
        # -- pattern_quality ----------------------------------------------
        pattern = 0.4
        # Reward a strong day move (more ATR = cleaner trend day)
        day_range = float(rth_data["high"].max() - rth_data["low"].min())
        if atr > 0:
            range_ratio = day_range / atr
            pattern += min(0.3, range_ratio * 0.1)
        # Reward tight pullback (bar low near 9 EMA for longs)
        if direction == Direction.LONG:
            ema_dist = abs(float(bar["low"]) - float(bar["ema_9"]))
        else:
            ema_dist = abs(float(bar["high"]) - float(bar["ema_9"]))
        if atr > 0:
            tightness = max(0, 1.0 - ema_dist / atr)
            pattern += tightness * 0.3
        pattern = min(1.0, pattern)

        # -- level_confluence ---------------------------------------------
        confluence = self._level_confluence(float(bar["close"]), levels, atr)

        # -- volume_confirmation ------------------------------------------
        vol_score = 0.5
        if "volume" in power_hour.columns and len(power_hour) >= 3:
            recent_vols = power_hour["volume"].iloc[-3:].values
            if len(recent_vols) == 3 and recent_vols[0] > 0:
                # Declining volume on the pullback is bullish for continuation
                if recent_vols[-1] < recent_vols[0]:
                    vol_score = 0.7
                if recent_vols[-1] < recent_vols[-2] < recent_vols[0]:
                    vol_score = 0.9

        # -- context_alignment --------------------------------------------
        # Time gate already guarantees power hour; reward mid-window
        ctx = 0.7  # baseline — we know it's power hour
        bar_time = power_hour.index[-1].time()
        # Sweet spot is 2:15-3:00 PM
        if time(14, 15) <= bar_time <= time(15, 0):
            ctx = 0.9
        ctx = min(1.0, ctx)

        # -- risk_reward --------------------------------------------------
        rr_score = min(1.0, rr / 3.0)

        # -- mtf_confluence -----------------------------------------------
        mtf_mapping = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }
        mtf_val = mtf_mapping.get(context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": round(pattern, 3),
            "level_confluence": round(confluence, 3),
            "volume_confirmation": round(vol_score, 3),
            "context_alignment": round(ctx, 3),
            "risk_reward": round(rr_score, 3),
            "mtf_confluence": round(mtf_val, 3),
        }

    @staticmethod
    def _level_confluence(
        price: float,
        levels: dict[str, float],
        atr: float,
    ) -> float:
        """Score how many key levels cluster near the entry price.

        Returns:
            Float between 0.0 and 1.0.
        """
        if atr <= 0:
            return 0.3
        threshold = 0.5 * atr
        count = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "vwap"):
            val = levels.get(key)
            if val is not None and abs(price - val) <= threshold:
                count += 1
        return min(1.0, 0.3 + count * 0.15)
