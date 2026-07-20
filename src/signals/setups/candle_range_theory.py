"""Candle Range Theory (CRT) setup detector.

CRT is a 3-candle pattern evaluated on 1-hour bars:
- Candle 1 (Accumulation): establishes the range at a key level
- Candle 2 (Manipulation): sweeps OUTSIDE the range then closes BACK INSIDE
- Candle 3 (Distribution): breaks the OPPOSITE side of the sweep

The 5-minute input data is resampled to 1H internally. Only the current
(most recent completed candle-3) 1H bar triggers a signal, which is then
emitted on the 5-minute timeframe at the bar's close.

High-probability session hours for candle 1: 1am, 5am, 9am, 1pm ET.
Confluence filter: FVG or MSS within last 10 bars on the 5m feed.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent.parent.parent / "data" / "signals.db"
)

_CRT_SCHEMA = """
CREATE TABLE IF NOT EXISTS crt_patterns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    candle1_time TEXT NOT NULL,
    candle1_high REAL NOT NULL,
    candle1_low REAL NOT NULL,
    candle2_time TEXT NOT NULL,
    candle2_sweep_direction TEXT NOT NULL,
    candle2_sweep_price REAL NOT NULL,
    candle3_time TEXT NOT NULL,
    candle3_break_direction TEXT NOT NULL,
    pattern_type TEXT NOT NULL,
    entry_price REAL,
    stop_price REAL,
    target1 REAL,
    target2 REAL,
    status TEXT DEFAULT 'DETECTED'
);
"""

# Session hours (ET) where candle 1 starting is highest probability
_HIGH_PROB_HOURS = frozenset({1, 5, 9, 13})


class CandleRangeTheorySetup(Setup):
    """Candle Range Theory 3-candle manipulation pattern detector.

    Resamples 5-minute input data to 1-hour bars internally and scans for
    the CRT accumulation/manipulation/distribution sequence. Signals are
    emitted at the 5-minute bar that corresponds to the close of the
    candle-3 confirmation bar.

    Only one signal is emitted per scan call (first valid pattern found
    scanning backward through the 1H DataFrame).
    """

    def __init__(
        self,
        min_range_atr: float = 1.0,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        db_path: str | None = None,
    ) -> None:
        """Initialize CRT setup.

        Args:
            min_range_atr: Minimum candle-1 range expressed as a multiple of
                the approximate 1H ATR (4 * last 5m ATR) to qualify.
            stop_buffer_atr: Extra ATR buffer added to the stop beyond the
                candle-2 manipulation wick.
            min_rr: Minimum risk:reward ratio to emit a signal.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to the project root.
        """
        self.min_range_atr = min_range_atr
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

    @property
    def name(self) -> SetupType:
        return SetupType.CANDLE_RANGE_THEORY

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for CRT 3-candle patterns on 1H resampled bars.

        Args:
            data: OHLCV DataFrame at 5-minute resolution with indicator
                columns. Required: open, high, low, close, volume, atr.
                Optional structure columns improve confluence scoring:
                fvg_in_bullish_zone, fvg_in_bearish_zone, structure_shift.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, etc.).
            context: Context dict. Must include 'instrument'. Optional:
                'session', 'regime', 'mtf_confluence'.

        Returns:
            List containing at most one Signal object.
        """
        instrument = context.get("instrument", "ES")

        required = {"open", "high", "low", "close", "volume", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < 12:
            # Need at least ~3 hours of 5m bars to form a 3-candle 1H pattern
            return []

        # Last known 5m ATR — use as basis for 1H ATR approximation
        atr_5m = float(data["atr"].iloc[-1])
        if pd.isna(atr_5m) or atr_5m <= 0:
            return []
        # Approximate 1H ATR: 4 * 5m ATR (square root of time scaling)
        atr_1h = 4.0 * atr_5m

        # ----------------------------------------------------------------
        # Resample 5m → 1H
        # ----------------------------------------------------------------
        df_1h = (
            data.resample("1h")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna(subset=["open", "high", "low", "close"])
        )

        if len(df_1h) < 3:
            return []

        rolling_avg_vol_5m = data["volume"].rolling(20, min_periods=5).mean()

        signals: list[Signal] = []

        # Scan from newest backward through last 20 1H bars
        max_1h_bars = min(20, len(df_1h))
        for i in range(len(df_1h) - 1, 1, -1):
            if i < 2:
                break
            if len(df_1h) - i > max_1h_bars:
                break
            if signals:
                break

            c1_idx = i - 2
            c2_idx = i - 1
            c3_idx = i

            c1_time = df_1h.index[c1_idx]
            c2_time = df_1h.index[c2_idx]
            c3_time = df_1h.index[c3_idx]

            c1_high = float(df_1h["high"].iloc[c1_idx])
            c1_low = float(df_1h["low"].iloc[c1_idx])
            c1_range = c1_high - c1_low

            # Filter: candle-1 range must be >= min_range_atr * 1H ATR
            if c1_range < self.min_range_atr * atr_1h:
                continue

            # Filter: high probability session hour for candle-1
            if c1_time.hour not in _HIGH_PROB_HOURS:
                continue

            c2_high = float(df_1h["high"].iloc[c2_idx])
            c2_low = float(df_1h["low"].iloc[c2_idx])
            c2_close = float(df_1h["close"].iloc[c2_idx])

            c3_high = float(df_1h["high"].iloc[c3_idx])
            c3_low = float(df_1h["low"].iloc[c3_idx])
            c3_close = float(df_1h["close"].iloc[c3_idx])

            # --------------------------------------------------------
            # Bullish CRT:
            #   C2 swept below C1 low and closed back inside
            #   C3 broke above C1 high
            # --------------------------------------------------------
            bullish = (
                c2_low < c1_low        # manipulation sweep below
                and c2_close > c1_low  # closed back inside
                and c3_close > c1_high # distribution up
            )

            # --------------------------------------------------------
            # Bearish CRT:
            #   C2 swept above C1 high and closed back inside
            #   C3 broke below C1 low
            # --------------------------------------------------------
            bearish = (
                c2_high > c1_high      # manipulation sweep above
                and c2_close < c1_high # closed back inside
                and c3_close < c1_low  # distribution down
            )

            if not bullish and not bearish:
                continue

            # --------------------------------------------------------
            # Find the 5m bar that corresponds to candle-3 close
            # (the bar at or just before the end of the c3 1H period)
            # --------------------------------------------------------
            bar_5m, ts_5m = self._get_5m_bar_at_1h_close(data, c3_time)
            if bar_5m is None:
                continue

            bar_vol = float(bar_5m["volume"])
            avg_vol = rolling_avg_vol_5m.get(ts_5m, bar_vol)
            if pd.isna(avg_vol) or avg_vol <= 0:
                avg_vol = bar_vol

            has_fvg_bull = bool(bar_5m.get("fvg_in_bullish_zone", False))
            has_fvg_bear = bool(bar_5m.get("fvg_in_bearish_zone", False))
            has_mss = self._recent_mss(data, ts_5m, lookback=10)

            if bullish:
                sig = self._build_bullish(
                    ts=ts_5m,
                    bar_5m=bar_5m,
                    c1_high=c1_high,
                    c1_low=c1_low,
                    c1_range=c1_range,
                    c2_low=c2_low,
                    c1_time=c1_time,
                    c2_time=c2_time,
                    c3_time=c3_time,
                    atr_5m=atr_5m,
                    bar_vol=bar_vol,
                    avg_vol=avg_vol,
                    has_fvg=has_fvg_bull,
                    has_mss=has_mss,
                    levels=levels,
                    context=context,
                    instrument=instrument,
                )
                if sig:
                    signals.append(sig)

            elif bearish:
                sig = self._build_bearish(
                    ts=ts_5m,
                    bar_5m=bar_5m,
                    c1_high=c1_high,
                    c1_low=c1_low,
                    c1_range=c1_range,
                    c2_high=c2_high,
                    c1_time=c1_time,
                    c2_time=c2_time,
                    c3_time=c3_time,
                    atr_5m=atr_5m,
                    bar_vol=bar_vol,
                    avg_vol=avg_vol,
                    has_fvg=has_fvg_bear,
                    has_mss=has_mss,
                    levels=levels,
                    context=context,
                    instrument=instrument,
                )
                if sig:
                    signals.append(sig)

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "min_range_atr": self.min_range_atr,
            "stop_buffer_atr": self.stop_buffer_atr,
        }

    # ------------------------------------------------------------------
    # Signal builders
    # ------------------------------------------------------------------

    def _build_bullish(
        self,
        ts: Any,
        bar_5m: pd.Series,
        c1_high: float,
        c1_low: float,
        c1_range: float,
        c2_low: float,
        c1_time: Any,
        c2_time: Any,
        c3_time: Any,
        atr_5m: float,
        bar_vol: float,
        avg_vol: float,
        has_fvg: bool,
        has_mss: bool,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Build a bullish CRT signal.

        Entry: close of the current 5m bar (C3 confirmed the breakout above C1 high).
        Stop: below the C2 manipulation sweep wick - stop_buffer_atr.
        Target: entry + (C1 range / 2) minimum (T1), or next key level.

        Args:
            ts: Timestamp of the trigger 5m bar.
            bar_5m: The trigger 5m bar series.
            c1_high: Candle-1 high price.
            c1_low: Candle-1 low price.
            c1_range: Candle-1 range (high - low).
            c2_low: Candle-2 sweep low (manipulation wick).
            c1_time: 1H timestamp for candle-1 (for logging).
            c2_time: 1H timestamp for candle-2 (for logging).
            c3_time: 1H timestamp for candle-3 (for logging).
            atr_5m: Current 5m ATR value.
            bar_vol: Volume on the trigger bar.
            avg_vol: Rolling average volume.
            has_fvg: Whether a bullish FVG exists near the current bar.
            has_mss: Whether a structure shift occurred in the last 10 bars.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol.

        Returns:
            Signal or None if R:R check fails.
        """
        entry = float(bar_5m["close"])
        stop = c2_low - self.stop_buffer_atr * atr_5m
        risk = entry - stop
        if risk <= 0:
            return None

        # T1: conservative — half of C1 range above entry
        t1 = entry + (c1_range / 2.0)
        # T2: next key level above
        t2 = self._find_target_above(entry, levels, atr_5m, risk)
        # Use T1 for signal (conservative); if T1 doesn't meet min_rr, skip
        target = t1 if (t1 - entry) / risk >= self.min_rr else t2
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        scores = self._score(
            c1_range=c1_range,
            atr_5m=atr_5m,
            rr=rr,
            bar_vol=bar_vol,
            avg_vol=avg_vol,
            has_fvg=has_fvg,
            has_mss=has_mss,
            c1_time=c1_time,
            direction="BULLISH",
            levels=levels,
            context=context,
            retest_price=c1_high,
        )

        self._log_pattern(
            instrument=instrument,
            c1_time=str(c1_time), c1_high=c1_high, c1_low=c1_low,
            c2_time=str(c2_time), sweep_dir="BEARISH", sweep_price=c2_low,
            c3_time=str(c3_time), break_dir="BULLISH",
            pattern_type="BULLISH_CRT",
            entry=entry, stop=stop, t1=t1, t2=t2,
        )

        notes = (
            f"CRT bullish — C1 ({c1_time}) range {c1_low:.2f}–{c1_high:.2f} ({c1_range:.2f} pts). "
            f"C2 swept below to {c2_low:.2f} then closed back inside (manipulation). "
            f"C3 broke above {c1_high:.2f} (distribution). "
            f"Entry {entry:.2f} → Stop {stop:.2f} → T1 {t1:.2f} (R:R {rr:.1f}). "
            f"FVG: {has_fvg}. MSS nearby: {has_mss}. Session hour: {c1_time.hour}h ET. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.CANDLE_RANGE_THEORY,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _build_bearish(
        self,
        ts: Any,
        bar_5m: pd.Series,
        c1_high: float,
        c1_low: float,
        c1_range: float,
        c2_high: float,
        c1_time: Any,
        c2_time: Any,
        c3_time: Any,
        atr_5m: float,
        bar_vol: float,
        avg_vol: float,
        has_fvg: bool,
        has_mss: bool,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Build a bearish CRT signal.

        Entry: close of the current 5m bar (C3 confirmed the break below C1 low).
        Stop: above the C2 manipulation sweep high + stop_buffer_atr.
        Target: entry - (C1 range / 2) minimum, or next key level below.

        Args:
            ts: Timestamp of the trigger 5m bar.
            bar_5m: The trigger 5m bar series.
            c1_high: Candle-1 high price.
            c1_low: Candle-1 low price.
            c1_range: Candle-1 range (high - low).
            c2_high: Candle-2 sweep high (manipulation wick).
            c1_time: 1H timestamp for candle-1 (for logging).
            c2_time: 1H timestamp for candle-2 (for logging).
            c3_time: 1H timestamp for candle-3 (for logging).
            atr_5m: Current 5m ATR value.
            bar_vol: Volume on the trigger bar.
            avg_vol: Rolling average volume.
            has_fvg: Whether a bearish FVG exists near the current bar.
            has_mss: Whether a structure shift occurred in the last 10 bars.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol.

        Returns:
            Signal or None if R:R check fails.
        """
        entry = float(bar_5m["close"])
        stop = c2_high + self.stop_buffer_atr * atr_5m
        risk = stop - entry
        if risk <= 0:
            return None

        # T1: conservative — half of C1 range below entry
        t1 = entry - (c1_range / 2.0)
        # T2: next key level below
        t2 = self._find_target_below(entry, levels, atr_5m, risk)
        target = t1 if (entry - t1) / risk >= self.min_rr else t2
        rr = (entry - target) / risk
        if rr < self.min_rr:
            return None

        scores = self._score(
            c1_range=c1_range,
            atr_5m=atr_5m,
            rr=rr,
            bar_vol=bar_vol,
            avg_vol=avg_vol,
            has_fvg=has_fvg,
            has_mss=has_mss,
            c1_time=c1_time,
            direction="BEARISH",
            levels=levels,
            context=context,
            retest_price=c1_low,
        )

        self._log_pattern(
            instrument=instrument,
            c1_time=str(c1_time), c1_high=c1_high, c1_low=c1_low,
            c2_time=str(c2_time), sweep_dir="BULLISH", sweep_price=c2_high,
            c3_time=str(c3_time), break_dir="BEARISH",
            pattern_type="BEARISH_CRT",
            entry=entry, stop=stop, t1=t1, t2=t2,
        )

        notes = (
            f"CRT bearish — C1 ({c1_time}) range {c1_low:.2f}–{c1_high:.2f} ({c1_range:.2f} pts). "
            f"C2 swept above to {c2_high:.2f} then closed back inside (manipulation). "
            f"C3 broke below {c1_low:.2f} (distribution). "
            f"Entry {entry:.2f} → Stop {stop:.2f} → T1 {t1:.2f} (R:R {rr:.1f}). "
            f"FVG: {has_fvg}. MSS nearby: {has_mss}. Session hour: {c1_time.hour}h ET. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.CANDLE_RANGE_THEORY,
            direction=Direction.SHORT,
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
        c1_range: float,
        atr_5m: float,
        rr: float,
        bar_vol: float,
        avg_vol: float,
        has_fvg: bool,
        has_mss: bool,
        c1_time: Any,
        direction: str,
        levels: dict[str, float],
        context: dict[str, Any],
        retest_price: float,
    ) -> dict[str, float]:
        """Compute six-dimension score breakdown for a CRT signal.

        Args:
            c1_range: Range of candle-1 in price points.
            atr_5m: Current 5m ATR value.
            rr: Risk:reward ratio.
            bar_vol: Volume on the trigger bar.
            avg_vol: Rolling average volume baseline.
            has_fvg: Whether an FVG aligns with the signal direction.
            has_mss: Whether a structure shift occurred in the last 10 bars.
            c1_time: Datetime of candle-1 (checked for high-probability hour).
            direction: "BULLISH" or "BEARISH".
            levels: Key levels dict.
            context: Context dict.
            retest_price: C1 extreme that was broken (c1_high for bull, c1_low for bear).

        Returns:
            Dict with six scoring dimensions, each 0.0–1.0.
        """
        # -- Pattern quality --
        # Based on C1 range relative to ATR and confluence indicators
        atr_1h = 4.0 * atr_5m
        range_quality = min(1.0, c1_range / (atr_1h * 1.5)) if atr_1h > 0 else 0.5
        fvg_boost = 0.15 if has_fvg else 0.0
        mss_boost = 0.10 if has_mss else 0.0
        hour_boost = 0.10 if (hasattr(c1_time, "hour") and c1_time.hour in _HIGH_PROB_HOURS) else 0.0
        pattern = min(1.0, range_quality + fvg_boost + mss_boost + hour_boost)

        # -- Level confluence --
        confluence = self._level_confluence(retest_price, levels, atr_5m)

        # -- Volume confirmation --
        # On a CRT breakout (C3), elevated volume is confirming
        vol_ratio = bar_vol / avg_vol if avg_vol > 0 else 1.0
        volume = min(1.0, vol_ratio / 2.0)

        # -- Context alignment --
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        ctx = min(1.0, ctx)

        # -- Risk:reward --
        rr_score = min(1.0, rr / 3.0)

        # -- MTF confluence --
        mtf = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}.get(
            context.get("mtf_confluence", "WEAK"), 0.4
        )

        return {
            "pattern_quality": round(pattern, 3),
            "level_confluence": round(confluence, 3),
            "volume_confirmation": round(volume, 3),
            "context_alignment": round(ctx, 3),
            "risk_reward": round(rr_score, 3),
            "mtf_confluence": round(mtf, 3),
        }

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _get_5m_bar_at_1h_close(
        self, data: pd.DataFrame, c3_1h_time: Any
    ) -> tuple[pd.Series | None, Any]:
        """Retrieve the 5m bar whose timestamp falls within the C3 1H period.

        Uses the last 5m bar that is <= c3_1h_time + 59 minutes (i.e., within
        the same hour). Falls back to the most recent bar in data if the
        timestamp is at or after c3_1h_time.

        Args:
            data: Full 5m OHLCV DataFrame.
            c3_1h_time: Start timestamp of the candle-3 1H bar.

        Returns:
            Tuple of (bar Series, timestamp) or (None, None) if not found.
        """
        try:
            # Find the last 5m bar whose index falls within the c3 1H period
            c3_end = c3_1h_time + pd.Timedelta(minutes=59)
            mask = (data.index >= c3_1h_time) & (data.index <= c3_end)
            subset = data.loc[mask]
            if subset.empty:
                # Fall back: last bar in the data if c3 is the most recent
                if data.index[-1] >= c3_1h_time:
                    return data.iloc[-1], data.index[-1]
                return None, None
            return subset.iloc[-1], subset.index[-1]
        except Exception:
            logger.debug("CRT: failed to find 5m bar for 1H close", exc_info=True)
            return None, None

    def _recent_mss(
        self, data: pd.DataFrame, ts: Any, lookback: int = 10
    ) -> bool:
        """Check whether a structure shift occurred within lookback bars of ts.

        Args:
            data: Full 5m OHLCV DataFrame. Requires 'structure_shift' column.
            ts: Reference timestamp — look back from here.
            lookback: Number of bars to search backward.

        Returns:
            True if a structure shift is found in the window.
        """
        if "structure_shift" not in data.columns:
            return False
        try:
            loc = data.index.get_loc(ts) if ts in data.index else len(data) - 1
            if isinstance(loc, slice):
                loc = loc.stop - 1
            start = max(0, loc - lookback)
            window = data["structure_shift"].iloc[start:loc + 1]
            return bool(window.astype(bool).any())
        except Exception:
            return False

    def _find_target_above(
        self, entry: float, levels: dict[str, float], atr: float, risk: float
    ) -> float:
        """Find the nearest key level above entry for a long target.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current 5m ATR value.
            risk: Risk in points (entry - stop).

        Returns:
            Target price.
        """
        candidates: list[float] = []
        for key in ("pdh", "onh", "or_high", "vwap"):
            val = levels.get(key)
            if val is not None and val > entry + 0.5 * atr:
                candidates.append(float(val))
        if candidates:
            nearest = min(candidates)
            if (nearest - entry) / risk >= self.min_rr:
                return nearest
        return entry + risk * self.min_rr

    def _find_target_below(
        self, entry: float, levels: dict[str, float], atr: float, risk: float
    ) -> float:
        """Find the nearest key level below entry for a short target.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current 5m ATR value.
            risk: Risk in points (stop - entry).

        Returns:
            Target price.
        """
        candidates: list[float] = []
        for key in ("pdl", "onl", "or_low", "vwap"):
            val = levels.get(key)
            if val is not None and val < entry - 0.5 * atr:
                candidates.append(float(val))
        if candidates:
            nearest = max(candidates)
            if (entry - nearest) / risk >= self.min_rr:
                return nearest
        return entry - risk * self.min_rr

    def _level_confluence(
        self, price: float, levels: dict[str, float], atr: float
    ) -> float:
        """Score how many key levels are near a given price.

        Args:
            price: Price to evaluate (typically the broken C1 extreme).
            levels: Key levels dict.
            atr: 5m ATR for proximity threshold.

        Returns:
            Confluence score 0.0–1.0.
        """
        if atr <= 0:
            return 0.3
        count = sum(
            1 for k in ("pdh", "pdl", "pdc", "onh", "onl")
            if levels.get(k) is not None and abs(price - levels[k]) <= 0.5 * atr
        )
        return min(1.0, 0.3 + count * 0.2)

    # ------------------------------------------------------------------
    # SQLite persistence
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Initialize SQLite database tables."""
        try:
            with self._connect() as conn:
                conn.executescript(_CRT_SCHEMA)
        except Exception:
            logger.debug("CRT: failed to init DB", exc_info=True)

    def _connect(self) -> sqlite3.Connection:
        """Open a WAL-mode SQLite connection.

        Returns:
            Open sqlite3.Connection.
        """
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _log_pattern(
        self,
        instrument: str,
        c1_time: str,
        c1_high: float,
        c1_low: float,
        c2_time: str,
        sweep_dir: str,
        sweep_price: float,
        c3_time: str,
        break_dir: str,
        pattern_type: str,
        entry: float,
        stop: float,
        t1: float,
        t2: float,
    ) -> None:
        """Persist a detected CRT pattern to SQLite.

        Args:
            instrument: Symbol (ES, NQ, GC).
            c1_time: ISO timestamp string of candle-1.
            c1_high: Candle-1 high price.
            c1_low: Candle-1 low price.
            c2_time: ISO timestamp string of candle-2.
            sweep_dir: Direction of C2 sweep ("BULLISH" or "BEARISH").
            sweep_price: Price of the C2 manipulation extreme.
            c3_time: ISO timestamp string of candle-3.
            break_dir: Direction of C3 break ("BULLISH" or "BEARISH").
            pattern_type: "BULLISH_CRT" or "BEARISH_CRT".
            entry: Entry price.
            stop: Stop price.
            t1: Conservative target price.
            t2: Aggressive / key-level target price.
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO crt_patterns (
                        symbol, candle1_time, candle1_high, candle1_low,
                        candle2_time, candle2_sweep_direction, candle2_sweep_price,
                        candle3_time, candle3_break_direction, pattern_type,
                        entry_price, stop_price, target1, target2, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'DETECTED')
                    """,
                    (
                        instrument, c1_time, c1_high, c1_low,
                        c2_time, sweep_dir, sweep_price,
                        c3_time, break_dir, pattern_type,
                        entry, stop, t1, t2,
                    ),
                )
        except Exception:
            logger.debug("CRT: failed to log pattern", exc_info=True)
