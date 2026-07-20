"""VWAP+EMA Magnet setup detector.

Trades pullbacks to the 9 EMA on confirmed trend days where price stays on one
side of VWAP for the entire session.  The thesis is simple: on genuine trend
days VWAP acts as a floor (uptrend) or ceiling (downtrend), and the 9 EMA
becomes the "magnet" level that institutional algorithms use for re-entry.
A clean hold of the 9 EMA on a pullback is high-probability continuation.

Detection logic:
1. Regime must be TRENDING.
2. Price must have stayed on one side of VWAP for >= 80% of today's RTH bars.
3. Price must not have crossed VWAP more than 2 times (noisy = not a trend day).
4. 9 EMA > 21 EMA (longs) or 9 EMA < 21 EMA (shorts) on the current bar.
5. No signals before 10:30 ET — trend day is not confirmed until then.
6. Pullback to within 3 points of the 9 EMA that HOLDS (does not close below).
7. Next bar makes a new high (long) / new low (short) as confirmation.

Entry : high of pullback-low bar + 1 tick (longs) / low of pullback-high bar - 1 tick (shorts)
Stop  : below pullback low - 0.3 ATR buffer (longs) / above pullback high + 0.3 ATR (shorts)
Target: previous swing high + 0.5 ATR extension (longs) / swing low - 0.5 ATR (shorts)
"""

from __future__ import annotations

import logging
from datetime import time
from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Regime, Setup, SetupType, Signal

logger = logging.getLogger(__name__)

# Default tick sizes per instrument — pulled from config at runtime when
# available, but kept here as a fallback so the module is self-contained.
_DEFAULT_TICK_SIZES: dict[str, float] = {
    "ES": 0.25,
    "NQ": 0.25,
    "GC": 0.10,
}

# Minimum time before signalling (10:30 ET).
_MIN_SIGNAL_TIME = time(10, 30)

# Proximity threshold in points for "near the 9 EMA".
_EMA_PROXIMITY_POINTS = 3.0

# Minimum fraction of bars that must be on one side of VWAP.
_VWAP_SIDE_THRESHOLD = 0.80

# Maximum VWAP crosses allowed on a trend day.
_MAX_VWAP_CROSSES = 2

# ATR multiplier for stop buffer.
_STOP_ATR_BUFFER = 0.3

# ATR multiplier for target extension beyond swing.
_TARGET_ATR_EXTENSION = 0.5


class VWAPEMAMagnetSetup(Setup):
    """Pullback-to-9-EMA on a confirmed VWAP trend day.

    This setup fires only on genuine one-directional trend days where price
    has held above (longs) or below (shorts) VWAP for the vast majority of the
    session.  It looks for a clean, short pullback to the 9 EMA that holds,
    then triggers on the first bar that confirms trend resumption.
    """

    def __init__(
        self,
        ema_proximity_points: float = _EMA_PROXIMITY_POINTS,
        vwap_side_threshold: float = _VWAP_SIDE_THRESHOLD,
        max_vwap_crosses: int = _MAX_VWAP_CROSSES,
        stop_atr_buffer: float = _STOP_ATR_BUFFER,
        target_atr_extension: float = _TARGET_ATR_EXTENSION,
        min_signal_time: time = _MIN_SIGNAL_TIME,
        lookback_bars: int = 30,
    ) -> None:
        """Initialize VWAP+EMA Magnet setup.

        Args:
            ema_proximity_points: Max distance (in points) from close to 9 EMA
                for the bar to count as a "pullback touch".
            vwap_side_threshold: Fraction of today's RTH bars that must be on
                one side of VWAP to confirm a trend day.
            max_vwap_crosses: If VWAP is crossed more than this many times, the
                session is not a clean trend day.
            stop_atr_buffer: ATR fraction added beyond the pullback extreme for
                the stop.
            target_atr_extension: ATR fraction added beyond the previous swing
                for the target.
            min_signal_time: Earliest time (ET) a signal can fire.  Before this,
                trend is not considered confirmed.
            lookback_bars: How many bars to scan backward for pullback setups.
        """
        self.ema_proximity_points = ema_proximity_points
        self.vwap_side_threshold = vwap_side_threshold
        self.max_vwap_crosses = max_vwap_crosses
        self.stop_atr_buffer = stop_atr_buffer
        self.target_atr_extension = target_atr_extension
        self.min_signal_time = min_signal_time
        self.lookback_bars = lookback_bars

    # ------------------------------------------------------------------
    # Setup interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> SetupType:
        return SetupType.VWAP_EMA_MAGNET

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for VWAP+EMA Magnet pullback signals.

        Args:
            data: OHLCV DataFrame with at least the columns:
                open, high, low, close, volume, ema_9, ema_21, vwap, atr.
                Index must be a timezone-aware DatetimeIndex.
            levels: Today's key levels (pdh, pdl, pdc, onh, onl, ...).
            context: Must contain 'instrument'.  Optional keys: 'regime',
                'rth_start', 'session', 'tick_size', 'mtf_confluence'.

        Returns:
            List of Signal objects (0 or 1 expected per call).
        """
        # ── 1. Regime gate ────────────────────────────────────────────
        regime = context.get("regime")
        if regime is None and "regime" in data.columns:
            regime = data["regime"].iloc[-1]

        if not self._is_trending(regime):
            return []

        # ── Validate required columns / index ─────────────────────────
        required_cols = {"open", "high", "low", "close", "volume",
                         "ema_9", "ema_21", "vwap", "atr"}
        if not required_cols.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        instrument = context.get("instrument", "ES")
        tick_size = context.get("tick_size", _DEFAULT_TICK_SIZES.get(instrument, 0.25))

        # ── 2. Use all session data (futures trade 23h/day) ───────────
        if len(data) < 15:
            return []

        # ── 3. Trend-day confirmation checks ──────────────────────────
        # 3c. Time gate — don't signal before min_signal_time
        latest_bar_time = data.index[-1].time()
        if latest_bar_time < self.min_signal_time:
            return []

        # 3d. Count VWAP crosses
        vwap_crosses = self._count_vwap_crosses(data)
        if vwap_crosses > self.max_vwap_crosses:
            return []

        # 3a. Determine dominant side relative to VWAP
        above_vwap = (data["close"] > data["vwap"]).sum()
        below_vwap = (data["close"] < data["vwap"]).sum()
        total_bars = len(data)

        above_pct = above_vwap / total_bars
        below_pct = below_vwap / total_bars

        if above_pct >= self.vwap_side_threshold:
            direction = Direction.LONG
            vwap_pct = above_pct
        elif below_pct >= self.vwap_side_threshold:
            direction = Direction.SHORT
            vwap_pct = below_pct
        else:
            return []

        # 3b. EMA alignment on the latest bar
        latest = data.iloc[-1]
        if direction == Direction.LONG and latest["ema_9"] <= latest["ema_21"]:
            return []
        if direction == Direction.SHORT and latest["ema_9"] >= latest["ema_21"]:
            return []

        # ── 4-7. Pullback detection + signal generation ───────────────
        signals: list[Signal] = []
        sig = self._detect_pullback(
            data, direction, instrument, tick_size,
            vwap_pct, levels, context,
        )
        if sig is not None:
            signals.append(sig)

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "ema_proximity_points": self.ema_proximity_points,
            "vwap_side_threshold": self.vwap_side_threshold,
            "max_vwap_crosses": self.max_vwap_crosses,
            "stop_atr_buffer": self.stop_atr_buffer,
            "target_atr_extension": self.target_atr_extension,
            "min_signal_time": self.min_signal_time.isoformat(),
            "lookback_bars": self.lookback_bars,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_trending(regime: Any) -> bool:
        """Return True if the regime value represents TRENDING."""
        if regime is None:
            return False
        if isinstance(regime, Regime):
            return regime == Regime.TRENDING
        return str(regime).upper() == Regime.TRENDING.value

    @staticmethod
    def _count_vwap_crosses(rth_data: pd.DataFrame) -> int:
        """Count the number of times price crossed VWAP during today's RTH.

        A cross is defined as the *close* switching from one side of VWAP to
        the other on consecutive bars.
        """
        above = rth_data["close"] > rth_data["vwap"]
        # .diff() is NaN for the first bar, so drop it; True->False or
        # False->True counts as a cross.
        crosses = above.astype(int).diff().abs().fillna(0)
        return int(crosses.sum())

    def _detect_pullback(
        self,
        rth_data: pd.DataFrame,
        direction: Direction,
        instrument: str,
        tick_size: float,
        vwap_pct: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Scan recent bars for a qualified pullback to the 9 EMA.

        The pullback must:
        - Come within ``ema_proximity_points`` of the 9 EMA.
        - NOT close on the wrong side of the 9 EMA.
        - Be followed by a bar that makes a new high (long) or new low (short)
          confirming trend resumption.

        Returns:
            A Signal if a valid pullback+confirmation is found, else None.
        """
        n = len(rth_data)
        scan_start = max(2, n - self.lookback_bars)

        for i in range(n - 1, scan_start, -1):
            confirm_bar = rth_data.iloc[i]
            pb_bar = rth_data.iloc[i - 1]
            pre_pb_bar = rth_data.iloc[i - 2]
            atr = pb_bar.get("atr", 0.0)
            if atr <= 0:
                continue

            ema_9_pb = pb_bar["ema_9"]

            # ── 4a. Pullback bar must be near the 9 EMA ──────────────
            if direction == Direction.LONG:
                distance = pb_bar["low"] - ema_9_pb
                near_ema = distance <= self.ema_proximity_points
            else:
                distance = ema_9_pb - pb_bar["high"]
                near_ema = distance <= self.ema_proximity_points

            if not near_ema:
                continue

            # ── 4b. Pullback bar must HOLD the 9 EMA ─────────────────
            if direction == Direction.LONG and pb_bar["close"] < ema_9_pb:
                continue
            if direction == Direction.SHORT and pb_bar["close"] > ema_9_pb:
                continue

            # ── 4c. Confirmation bar makes a new high/low ────────────
            if direction == Direction.LONG:
                if confirm_bar["high"] <= pb_bar["high"]:
                    continue
            else:
                if confirm_bar["low"] >= pb_bar["low"]:
                    continue

            # ── 5. Compute entry / stop / target ─────────────────────
            if direction == Direction.LONG:
                entry = pb_bar["high"] + tick_size
                stop = pb_bar["low"] - self.stop_atr_buffer * atr
                swing_high = self._find_swing_high(rth_data, i - 1)
                target = swing_high + self.target_atr_extension * atr
            else:
                entry = pb_bar["low"] - tick_size
                stop = pb_bar["high"] + self.stop_atr_buffer * atr
                swing_low = self._find_swing_low(rth_data, i - 1)
                target = swing_low - self.target_atr_extension * atr

            risk = abs(entry - stop)
            reward = abs(target - entry)
            if risk <= 0:
                continue
            rr = round(reward / risk, 2)
            if rr < 1.0:
                continue

            # ── 6. Scoring ───────────────────────────────────────────
            pb_length = self._pullback_length(rth_data, i - 1, direction)
            scores = self._score(
                pb_bar, confirm_bar, rth_data, pb_length,
                atr, rr, levels, context,
            )

            # ── 7. Build notes string ────────────────────────────────
            dir_label = "LONG" if direction == Direction.LONG else "SHORT"
            notes = (
                f"VWAP+EMA magnet {dir_label} -- confirmed trend day "
                f"(price {'above' if direction == Direction.LONG else 'below'} "
                f"VWAP for {vwap_pct * 100:.0f}% of session). "
                f"Clean {pb_length}-bar pullback to 9 EMA ({ema_9_pb:.2f}) held. "
                f"Trend resumption confirmed. "
                f"Entry {entry:.2f} -> Stop {stop:.2f} -> "
                f"Target {target:.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'TRENDING')}"
            )

            return Signal(
                timestamp=rth_data.index[i],
                instrument=instrument,
                setup_type=SetupType.VWAP_EMA_MAGNET,
                direction=direction,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=notes,
            )

        return None

    # ------------------------------------------------------------------
    # Swing / pullback helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_swing_high(data: pd.DataFrame, before_idx: int) -> float:
        """Find the most recent swing high before ``before_idx``.

        A swing high is a bar whose high is higher than both its neighbours.
        Falls back to the highest high in the window if no classic swing found.
        """
        search_start = max(0, before_idx - 30)
        window = data.iloc[search_start:before_idx]
        if window.empty:
            return data.iloc[before_idx]["high"]

        highs = window["high"].values
        for j in range(len(highs) - 2, 0, -1):
            if highs[j] > highs[j - 1] and highs[j] > highs[j + 1]:
                return float(highs[j])

        return float(np.max(highs))

    @staticmethod
    def _find_swing_low(data: pd.DataFrame, before_idx: int) -> float:
        """Find the most recent swing low before ``before_idx``."""
        search_start = max(0, before_idx - 30)
        window = data.iloc[search_start:before_idx]
        if window.empty:
            return data.iloc[before_idx]["low"]

        lows = window["low"].values
        for j in range(len(lows) - 2, 0, -1):
            if lows[j] < lows[j - 1] and lows[j] < lows[j + 1]:
                return float(lows[j])

        return float(np.min(lows))

    def _pullback_length(
        self, data: pd.DataFrame, pb_idx: int, direction: Direction,
    ) -> int:
        """Count how many consecutive bars constitute the pullback.

        Walks backward from ``pb_idx`` while bars remain "pulling back"
        (i.e. making lower highs for longs / higher lows for shorts or
        staying near the 9 EMA).
        """
        count = 1
        for j in range(pb_idx - 1, max(pb_idx - 10, 0), -1):
            bar = data.iloc[j]
            next_bar = data.iloc[j + 1]
            if direction == Direction.LONG:
                # Bar is pulling back if it's making a lower high
                if bar["high"] >= next_bar["high"]:
                    break
            else:
                if bar["low"] <= next_bar["low"]:
                    break
            count += 1
        return count

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        pb_bar: pd.Series,
        confirm_bar: pd.Series,
        data: pd.DataFrame,
        pb_length: int,
        atr: float,
        rr: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Calculate score breakdown across all dimensions.

        Args:
            pb_bar: The pullback bar (where price tested the 9 EMA).
            confirm_bar: The confirmation bar (makes new high/low).
            data: Full RTH DataFrame (for volume comparisons).
            pb_length: Number of bars in the pullback.
            atr: Current ATR value.
            rr: Risk-reward ratio.
            levels: Today's key levels.
            context: Session / regime context dict.

        Returns:
            Dict with keys matching the scoring weight dimensions.
        """
        # ── pattern_quality ──────────────────────────────────────────
        # Fewer bars = cleaner pullback.  1-3 bars is ideal.
        if pb_length <= 3:
            pattern = 0.9
        elif pb_length <= 5:
            pattern = 0.7
        elif pb_length <= 7:
            pattern = 0.5
        else:
            pattern = 0.3

        # Bonus: strong body on confirmation bar
        confirm_range = confirm_bar["high"] - confirm_bar["low"]
        if confirm_range > 0:
            confirm_body = abs(confirm_bar["close"] - confirm_bar["open"])
            body_ratio = confirm_body / confirm_range
            pattern = min(1.0, pattern + body_ratio * 0.1)

        # ── level_confluence ─────────────────────────────────────────
        confluence = self._level_confluence(pb_bar["ema_9"], levels, atr)

        # ── volume_confirmation ──────────────────────────────────────
        # Volume should decline on pullback and expand on confirmation.
        vol_score = 0.5
        recent_avg_vol = data["volume"].iloc[-20:].mean() if len(data) >= 20 else data["volume"].mean()
        if recent_avg_vol > 0:
            # Pullback bar should have below-average volume (exhaustion)
            if pb_bar["volume"] < recent_avg_vol:
                vol_score += 0.2
            # Confirmation bar should have above-average volume (resumption)
            if confirm_bar["volume"] > recent_avg_vol:
                vol_score += 0.2
        vol_score = min(1.0, vol_score)

        # ── context_alignment ────────────────────────────────────────
        ctx = 0.5
        session = context.get("session", "")
        # Prime windows for trend continuation
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        # Being past 10:30 is already a gate, but 10:30-12:00 is the
        # strongest trend-continuation window.
        bar_time = pb_bar.name.time() if hasattr(pb_bar.name, "time") else None
        if bar_time is not None and time(10, 30) <= bar_time <= time(12, 0):
            ctx += 0.1
        ctx = min(1.0, ctx)

        # ── risk_reward ──────────────────────────────────────────────
        rr_score = min(1.0, rr / 3.0)

        # ── mtf_confluence ───────────────────────────────────────────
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
    def _level_confluence(price: float, levels: dict[str, float], atr: float) -> float:
        """Score how many key levels sit near ``price``.

        Each level within 0.5 ATR adds +0.2 to the base score of 0.3,
        capped at 1.0.
        """
        if atr <= 0:
            return 0.3
        threshold = 0.5 * atr
        count = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "vwap"):
            val = levels.get(key)
            if val is not None and abs(price - val) <= threshold:
                count += 1
        return min(1.0, 0.3 + count * 0.2)
