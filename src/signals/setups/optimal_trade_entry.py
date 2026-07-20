"""Optimal Trade Entry (OTE) setup detector.

Identifies the ICT Optimal Trade Entry zone — the 62%–79% Fibonacci retracement
of the swing leg that caused a market structure shift (CHoCH). Price retracing
into this zone after a confirmed structural break is considered a high-probability
entry aligned with the new directional bias.

Detection logic:
1. Find the most recent CHoCH bar in the last N bars via `structure_shift=True`.
2. Read swing_high and swing_low from that region to define the structural swing.
3. Compute the OTE Fibonacci zone:
   - Bullish OTE (after bullish CHoCH): from swing_high down
       OTE bottom = swing_high - range * 0.79
       OTE top    = swing_high - range * 0.62
       Entry      = swing_high - range * 0.705  (midpoint, 70.5% level)
   - Bearish OTE (after bearish CHoCH): from swing_low up
       OTE top    = swing_low + range * 0.79
       OTE bottom = swing_low + range * 0.62
       Entry      = swing_low + range * 0.705
4. Signal: bullish when current bar's low enters the OTE zone AND bar closes above
   the OTE bottom (reaction inside zone). Bearish is the mirror.
5. Stop: beyond the 100% retracement + ATR buffer.
6. Target: the swing high (long) or swing low (short) that caused the shift.

Confluence scoring:
- Tight retest (within 0.3 ATR of the 70.5% level): +pattern_quality
- FVG inside the OTE zone: +pattern_quality
- Key level overlap (PDH/PDL/PDC/ONH/ONL): +level_confluence per level
- TRENDING regime: +context_alignment
- NY_OPEN / AFTERNOON session: +context_alignment
- Volume increase on the reaction candle: +volume_confirmation
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import (
    Direction,
    Setup,
    SetupType,
    Signal,
    clamp_scan_start_to_today,
)

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "signals.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ote_zones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    swing_high REAL NOT NULL,
    swing_low REAL NOT NULL,
    fib_62_price REAL NOT NULL,
    fib_79_price REAL NOT NULL,
    fib_705_price REAL NOT NULL,
    mss_time TEXT NOT NULL,
    creation_time TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    reaction_type TEXT
);
"""


class OptimalTradeEntrySetup(Setup):
    """ICT Optimal Trade Entry (OTE) zone setup detector.

    After a confirmed market structure shift (CHoCH), computes the 62%–79%
    Fibonacci retracement of the causal swing leg and waits for price to
    react inside that zone. Only one signal is emitted per CHoCH event to
    prevent double-triggering.
    """

    def __init__(
        self,
        fib_start: float = 0.62,
        fib_end: float = 0.79,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        max_choch_age_bars: int = 50,
        db_path: str | None = None,
    ) -> None:
        """Initialize OTE setup.

        Args:
            fib_start: Lower Fibonacci boundary of the OTE zone (default 0.62).
            fib_end: Upper Fibonacci boundary of the OTE zone (default 0.79).
            stop_buffer_atr: Extra ATR buffer added beyond the 100% retracement
                for stop placement.
            min_rr: Minimum risk:reward ratio required to emit a signal.
            max_choch_age_bars: Maximum bars to look back for a recent CHoCH.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to the project root.
        """
        self.fib_start = fib_start
        self.fib_end = fib_end
        self.fib_mid = (fib_start + fib_end) / 2.0  # 70.5% midpoint
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_choch_age_bars = max_choch_age_bars

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

        # Track CHoCH swing midpoints that have already fired a signal this
        # session so we never double-trigger the same OTE zone.
        self._last_triggered: set[float] = set()

    @property
    def name(self) -> SetupType:
        """The setup type identifier."""
        return SetupType.OPTIMAL_TRADE_ENTRY

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for Optimal Trade Entry reactions inside the Fibonacci OTE zone.

        Args:
            data: OHLCV DataFrame with indicator columns already computed.
                Required columns: open, high, low, close, volume, atr,
                structure_shift (bool), structure_direction (str),
                swing_high (float), swing_low (float).
                Optional but used: fvg_in_bullish_zone, fvg_in_bearish_zone,
                ema_9, ema_21, regime.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, vwap, etc.).
            context: Context dict. Must include 'instrument'. Optional keys:
                'session', 'regime', 'mtf_confluence'.

        Returns:
            List containing at most one Signal object per call.
        """
        instrument = context.get("instrument", "ES")

        required = {
            "open", "high", "low", "close", "volume", "atr",
            "structure_shift", "structure_direction", "swing_high", "swing_low",
        }
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < 5:
            return []

        # Clamp scan window to today's session — avoids stale prior-day CHoCH.
        scan_start_idx = len(data) - self.max_choch_age_bars
        scan_start_idx = clamp_scan_start_to_today(data, scan_start_idx)

        # ----------------------------------------------------------------
        # Step 1: Find the most recent CHoCH bar in the lookback window
        # ----------------------------------------------------------------
        lookback = data.iloc[scan_start_idx:]
        shift_mask = lookback["structure_shift"].astype(bool)
        if not shift_mask.any():
            return []

        # Most recent CHoCH position within the lookback slice
        choch_iloc = int(np.where(shift_mask.values)[0][-1])
        choch_bar = lookback.iloc[choch_iloc]
        choch_ts = lookback.index[choch_iloc]

        new_direction = str(choch_bar["structure_direction"])

        # ----------------------------------------------------------------
        # Step 2: Determine the structural swing bounds
        # ----------------------------------------------------------------
        # We read the swing_high and swing_low values at (or near) the CHoCH
        # bar. Scan a small window around the CHoCH bar for valid values.
        window_start = max(0, choch_iloc - 10)
        window_end = choch_iloc + 1
        choch_window = lookback.iloc[window_start:window_end]

        swing_highs = choch_window["swing_high"].dropna()
        swing_lows = choch_window["swing_low"].dropna()

        if swing_highs.empty or swing_lows.empty:
            return []

        swing_high = float(swing_highs.iloc[-1])
        swing_low = float(swing_lows.iloc[-1])

        if swing_high <= swing_low or swing_high <= 0 or swing_low <= 0:
            return []

        swing_range = swing_high - swing_low

        # Use the 70.5% midpoint as a unique zone identifier for dedup tracking
        if new_direction == "BULLISH":
            zone_id = round(swing_high - swing_range * self.fib_mid, 4)
        else:
            zone_id = round(swing_low + swing_range * self.fib_mid, 4)

        if zone_id in self._last_triggered:
            return []

        # ----------------------------------------------------------------
        # Step 3: Compute OTE zone boundaries
        # ----------------------------------------------------------------
        if new_direction == "BULLISH":
            ote_top = swing_high - swing_range * self.fib_start   # 62% level
            ote_bottom = swing_high - swing_range * self.fib_end  # 79% level
            fib_705 = swing_high - swing_range * self.fib_mid
        else:  # BEARISH
            ote_bottom = swing_low + swing_range * self.fib_start  # 62% level
            ote_top = swing_low + swing_range * self.fib_end       # 79% level
            fib_705 = swing_low + swing_range * self.fib_mid

        # ----------------------------------------------------------------
        # Step 4: Scan bars AFTER the CHoCH for an OTE reaction
        # ----------------------------------------------------------------
        post_choch_start = scan_start_idx + choch_iloc + 1
        if post_choch_start >= len(data):
            return []
        post_choch = data.iloc[post_choch_start:]
        if len(post_choch) < 1:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        for i in range(len(post_choch)):
            if signals:
                break

            bar = post_choch.iloc[i]
            ts = post_choch.index[i]

            atr_val = float(bar.get("atr", 0))
            if pd.isna(atr_val) or atr_val <= 0:
                continue

            if new_direction == "BULLISH":
                sig = self._check_bullish_ote(
                    bar=bar,
                    ts=ts,
                    ote_top=ote_top,
                    ote_bottom=ote_bottom,
                    fib_705=fib_705,
                    swing_low=swing_low,
                    swing_high=swing_high,
                    atr_val=atr_val,
                    rolling_avg_vol=rolling_avg_vol,
                    levels=levels,
                    context=context,
                    instrument=instrument,
                    choch_ts=choch_ts,
                    zone_id=zone_id,
                    swing_high_val=swing_high,
                    swing_low_val=swing_low,
                    fib_62=ote_top,
                    fib_79=ote_bottom,
                )
                if sig:
                    signals.append(sig)

            elif new_direction == "BEARISH":
                sig = self._check_bearish_ote(
                    bar=bar,
                    ts=ts,
                    ote_top=ote_top,
                    ote_bottom=ote_bottom,
                    fib_705=fib_705,
                    swing_high=swing_high,
                    swing_low=swing_low,
                    atr_val=atr_val,
                    rolling_avg_vol=rolling_avg_vol,
                    levels=levels,
                    context=context,
                    instrument=instrument,
                    choch_ts=choch_ts,
                    zone_id=zone_id,
                    swing_high_val=swing_high,
                    swing_low_val=swing_low,
                    fib_62=ote_bottom,
                    fib_79=ote_top,
                )
                if sig:
                    signals.append(sig)

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "fib_start": self.fib_start,
            "fib_end": self.fib_end,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "max_choch_age_bars": self.max_choch_age_bars,
        }

    # ------------------------------------------------------------------
    # OTE entry checkers
    # ------------------------------------------------------------------

    def _check_bullish_ote(
        self,
        bar: pd.Series,
        ts: Any,
        ote_top: float,
        ote_bottom: float,
        fib_705: float,
        swing_low: float,
        swing_high: float,
        atr_val: float,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
        choch_ts: Any,
        zone_id: float,
        swing_high_val: float,
        swing_low_val: float,
        fib_62: float,
        fib_79: float,
    ) -> Signal | None:
        """Check whether this bar is a valid bullish OTE reaction.

        Conditions:
        - Bar's low enters the OTE zone (low <= ote_top and low >= ote_bottom).
        - Bar closes above the OTE bottom (ote_bottom), showing a reaction.

        Args:
            bar: Current OHLCV bar as a Series.
            ts: Timestamp of the current bar.
            ote_top: Upper boundary of the OTE zone (62% retracement level).
            ote_bottom: Lower boundary of the OTE zone (79% retracement level).
            fib_705: 70.5% Fibonacci level (OTE zone midpoint / entry price).
            swing_low: Swing low of the causal structural leg (stop reference).
            swing_high: Swing high of the causal structural leg (target reference).
            atr_val: Current ATR value.
            rolling_avg_vol: Pre-computed 20-bar rolling average volume Series.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.
            choch_ts: Timestamp of the CHoCH bar.
            zone_id: Unique float used for dedup tracking.
            swing_high_val: Swing high price (for DB storage).
            swing_low_val: Swing low price (for DB storage).
            fib_62: 62% fib price (for DB storage).
            fib_79: 79% fib price (for DB storage).

        Returns:
            Signal if all conditions are met, else None.
        """
        # Bar's low must dip into the OTE zone
        entered_zone = bar["low"] <= ote_top and bar["low"] >= ote_bottom - atr_val * 0.1
        close_above_bottom = bar["close"] > ote_bottom
        if not (entered_zone and close_above_bottom):
            return None

        entry = fib_705

        # Stop: below the 100% retracement (the swing_low) + ATR buffer
        stop = swing_low - self.stop_buffer_atr * atr_val
        risk = entry - stop
        if risk <= 0:
            return None

        # Target: the swing_high that caused the structure shift
        target = swing_high
        if (target - entry) <= 0:
            target = entry + risk * self.min_rr
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = abs(bar["low"] - fib_705) <= 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bullish_zone", False))

        scores = self._score(
            reaction_extreme=bar["low"],
            fib_705=fib_705,
            atr_val=atr_val,
            rr=rr,
            bar_volume=float(bar["volume"]),
            avg_vol=float(avg_vol),
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            direction="BULLISH",
            levels=levels,
            context=context,
            ote_top=ote_top,
            ote_bottom=ote_bottom,
        )

        self._last_triggered.add(zone_id)
        self._store_zone(
            symbol=instrument,
            direction="BULLISH",
            swing_high=swing_high_val,
            swing_low=swing_low_val,
            fib_62=fib_62,
            fib_79=fib_79,
            fib_705=fib_705,
            mss_time=str(choch_ts),
            creation_time=str(ts),
            reaction_type="BULLISH_OTE",
        )

        notes = (
            f"OTE bullish — structural swing {swing_low:.2f}→{swing_high:.2f} "
            f"(range {swing_high - swing_low:.2f} pts). "
            f"OTE zone {ote_bottom:.2f}–{ote_top:.2f}; 70.5% entry {fib_705:.2f}. "
            f"Bar low {bar['low']:.2f} entered zone, closed {bar['close']:.2f} (held). "
            f"Stop {stop:.2f} (below swing low {swing_low:.2f}) → "
            f"Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG in zone: {has_fvg}. Tight: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}."
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.OPTIMAL_TRADE_ENTRY,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _check_bearish_ote(
        self,
        bar: pd.Series,
        ts: Any,
        ote_top: float,
        ote_bottom: float,
        fib_705: float,
        swing_high: float,
        swing_low: float,
        atr_val: float,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
        choch_ts: Any,
        zone_id: float,
        swing_high_val: float,
        swing_low_val: float,
        fib_62: float,
        fib_79: float,
    ) -> Signal | None:
        """Check whether this bar is a valid bearish OTE reaction.

        Conditions:
        - Bar's high enters the OTE zone (high >= ote_bottom and high <= ote_top).
        - Bar closes below the OTE top (ote_top), showing a reaction.

        Args:
            bar: Current OHLCV bar as a Series.
            ts: Timestamp of the current bar.
            ote_top: Upper boundary of the OTE zone (79% retracement level).
            ote_bottom: Lower boundary of the OTE zone (62% retracement level).
            fib_705: 70.5% Fibonacci level (OTE zone midpoint / entry price).
            swing_high: Swing high of the causal structural leg (stop reference).
            swing_low: Swing low of the causal structural leg (target reference).
            atr_val: Current ATR value.
            rolling_avg_vol: Pre-computed 20-bar rolling average volume Series.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.
            choch_ts: Timestamp of the CHoCH bar.
            zone_id: Unique float used for dedup tracking.
            swing_high_val: Swing high price (for DB storage).
            swing_low_val: Swing low price (for DB storage).
            fib_62: 62% fib price (for DB storage).
            fib_79: 79% fib price (for DB storage).

        Returns:
            Signal if all conditions are met, else None.
        """
        # Bar's high must rally into the OTE zone
        entered_zone = bar["high"] >= ote_bottom and bar["high"] <= ote_top + atr_val * 0.1
        close_below_top = bar["close"] < ote_top
        if not (entered_zone and close_below_top):
            return None

        entry = fib_705

        # Stop: above the 100% retracement (the swing_high) + ATR buffer
        stop = swing_high + self.stop_buffer_atr * atr_val
        risk = stop - entry
        if risk <= 0:
            return None

        # Target: the swing_low that caused the structure shift
        target = swing_low
        if (entry - target) <= 0:
            target = entry - risk * self.min_rr
        rr = (entry - target) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = abs(bar["high"] - fib_705) <= 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bearish_zone", False))

        scores = self._score(
            reaction_extreme=bar["high"],
            fib_705=fib_705,
            atr_val=atr_val,
            rr=rr,
            bar_volume=float(bar["volume"]),
            avg_vol=float(avg_vol),
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            direction="BEARISH",
            levels=levels,
            context=context,
            ote_top=ote_top,
            ote_bottom=ote_bottom,
        )

        self._last_triggered.add(zone_id)
        self._store_zone(
            symbol=instrument,
            direction="BEARISH",
            swing_high=swing_high_val,
            swing_low=swing_low_val,
            fib_62=fib_62,
            fib_79=fib_79,
            fib_705=fib_705,
            mss_time=str(choch_ts),
            creation_time=str(ts),
            reaction_type="BEARISH_OTE",
        )

        notes = (
            f"OTE bearish — structural swing {swing_high:.2f}→{swing_low:.2f} "
            f"(range {swing_high - swing_low:.2f} pts). "
            f"OTE zone {ote_bottom:.2f}–{ote_top:.2f}; 70.5% entry {fib_705:.2f}. "
            f"Bar high {bar['high']:.2f} entered zone, closed {bar['close']:.2f} (rejected). "
            f"Stop {stop:.2f} (above swing high {swing_high:.2f}) → "
            f"Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG in zone: {has_fvg}. Tight: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}."
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.OPTIMAL_TRADE_ENTRY,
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
        reaction_extreme: float,
        fib_705: float,
        atr_val: float,
        rr: float,
        bar_volume: float,
        avg_vol: float,
        tight_retest: bool,
        has_fvg: bool,
        direction: str,
        levels: dict[str, float],
        context: dict[str, Any],
        ote_top: float,
        ote_bottom: float,
    ) -> dict[str, float]:
        """Compute six-dimension score breakdown for an OTE signal.

        Args:
            reaction_extreme: The bar's extreme that entered the OTE zone
                (low for bullish, high for bearish).
            fib_705: 70.5% Fibonacci entry price.
            atr_val: Current ATR value.
            rr: Risk:reward ratio.
            bar_volume: Volume on the reaction bar.
            avg_vol: Rolling 20-bar average volume.
            tight_retest: Whether the reaction extreme was within 0.3 ATR of
                the 70.5% level.
            has_fvg: Whether an FVG exists inside the OTE zone.
            direction: "BULLISH" or "BEARISH".
            levels: Key levels dict.
            context: Context dict.
            ote_top: Upper OTE zone price boundary.
            ote_bottom: Lower OTE zone price boundary.

        Returns:
            Dict with six scoring dimensions, each 0.0–1.0.
        """
        # -- Pattern quality --
        # Base 0.6; +0.2 for tight retest near 70.5%; +0.2 for FVG confluence.
        pattern = 0.6
        if tight_retest:
            pattern = min(1.0, pattern + 0.2)
        if has_fvg:
            pattern = min(1.0, pattern + 0.2)

        # -- Level confluence --
        # Score how many key levels fall inside or adjacent to the OTE zone.
        zone_mid = (ote_top + ote_bottom) / 2.0
        confluence = self._level_confluence(zone_mid, ote_top, ote_bottom, levels, atr_val)

        # -- Volume confirmation --
        # On the reaction candle we WANT volume to be at least average or higher,
        # indicating genuine demand/supply entering at the OTE zone.
        vol_ratio = bar_volume / avg_vol if avg_vol > 0 else 1.0
        if vol_ratio >= 1.2:
            volume = min(1.0, 0.7 + (vol_ratio - 1.0) * 0.2)
        elif vol_ratio >= 0.8:
            volume = 0.6
        else:
            # Very low volume on the reaction — less conviction
            volume = max(0.2, 0.4 * vol_ratio)
        volume = min(1.0, volume)

        # -- Context alignment --
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx = min(1.0, ctx + 0.2)
        regime = context.get("regime", "")
        if regime == "TRENDING":
            ctx = min(1.0, ctx + 0.2)
        elif regime in ("RANGE", "CHOP"):
            ctx = max(0.0, ctx - 0.1)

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

    def _level_confluence(
        self,
        zone_mid: float,
        ote_top: float,
        ote_bottom: float,
        levels: dict[str, float],
        atr: float,
    ) -> float:
        """Score how many key levels overlap with the OTE zone.

        A key level is considered overlapping if it falls within the zone
        boundaries or within 0.5 ATR of the zone midpoint.

        Args:
            zone_mid: Midpoint of the OTE zone.
            ote_top: Upper boundary of the OTE zone.
            ote_bottom: Lower boundary of the OTE zone.
            levels: Key levels dict.
            atr: ATR value for proximity threshold.

        Returns:
            Confluence score 0.0–1.0.
        """
        if atr <= 0:
            return 0.3
        proximity = 0.5 * atr
        count = 0
        for key in ("pdh", "pdl", "pdc", "onh", "onl", "vwap"):
            val = levels.get(key)
            if val is None:
                continue
            # Level is in zone or very close to zone midpoint
            in_zone = ote_bottom <= float(val) <= ote_top
            near_mid = abs(float(val) - zone_mid) <= proximity
            if in_zone or near_mid:
                count += 1
        return min(1.0, 0.3 + count * 0.2)

    # ------------------------------------------------------------------
    # SQLite persistence
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Initialize the SQLite database table for OTE zones."""
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except Exception:
            logger.debug("OptimalTradeEntry: failed to init DB", exc_info=True)

    def _connect(self) -> sqlite3.Connection:
        """Open a WAL-mode SQLite connection.

        Returns:
            Open sqlite3.Connection configured for WAL journal mode.
        """
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _store_zone(
        self,
        symbol: str,
        direction: str,
        swing_high: float,
        swing_low: float,
        fib_62: float,
        fib_79: float,
        fib_705: float,
        mss_time: str,
        creation_time: str,
        reaction_type: str | None = None,
    ) -> None:
        """Persist a triggered OTE zone to SQLite.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).
            direction: "BULLISH" or "BEARISH".
            swing_high: Swing high price of the causal structural leg.
            swing_low: Swing low price of the causal structural leg.
            fib_62: Price at the 62% Fibonacci retracement level.
            fib_79: Price at the 79% Fibonacci retracement level.
            fib_705: Price at the 70.5% Fibonacci retracement level (entry).
            mss_time: ISO timestamp of the CHoCH bar.
            creation_time: ISO timestamp of the reaction bar.
            reaction_type: Optional label for the reaction pattern.
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO ote_zones
                        (symbol, direction, swing_high, swing_low,
                         fib_62_price, fib_79_price, fib_705_price,
                         mss_time, creation_time, status, reaction_type)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
                    """,
                    (
                        symbol, direction, swing_high, swing_low,
                        fib_62, fib_79, fib_705,
                        mss_time, creation_time, reaction_type,
                    ),
                )
        except Exception:
            logger.debug("OptimalTradeEntry: failed to store zone", exc_info=True)

    def _load_active_zones(self, symbol: str) -> list[dict[str, Any]]:
        """Load all ACTIVE OTE zones for the given symbol from SQLite.

        Useful for restoring state after a restart without re-scanning.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).

        Returns:
            List of row dicts from the ote_zones table with status='ACTIVE'.
        """
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM ote_zones WHERE symbol = ? AND status = 'ACTIVE'",
                    (symbol,),
                ).fetchall()
                return [dict(r) for r in rows]
        except Exception:
            logger.debug("OptimalTradeEntry: failed to load active zones", exc_info=True)
            return []
