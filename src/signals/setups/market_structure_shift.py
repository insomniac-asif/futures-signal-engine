"""Market Structure Shift (MSS / CHoCH) setup detector.

STATUS: PARTIALLY DISABLED (2026-03-18)
ES: PF=1.09, 26 trades (ENABLED — positive but thin sample, needs more data)
NQ: PF=0.98, 29 trades (DISABLED — stops slightly too wide)
GC: PF=0.91, 25 trades (DISABLED — insufficient sample)
All instruments need ≥30 trades to properly evaluate. Re-check after 3+ months.

Detection logic:
1. Find the most recent Change of Character (CHoCH) bar in the last N bars.
   The `structure_shift=True` column marks exactly when a CHoCH occurred.
2. Obtain `last_choch_price` from that bar — the level now being retested.
3. Determine new direction from `structure_direction` column after the shift.
4. For BULLISH MSS (bearish → bullish): wait for a pullback that touches within
   0.5 ATR of last_choch_price AND closes above it (support holds).
5. For BEARISH MSS (bullish → bearish): wait for a rally that touches within
   0.5 ATR of last_choch_price AND closes below it (resistance holds).
6. Each CHoCH level only triggers one signal (tracked via `_last_triggered`).

Confluence scoring:
- MSS level aligns with key level (PDH/PDL/PDC/ONH/ONL): +0.2 level_confluence
- FVG at retest zone: pattern_quality = 0.9
- Volume below average on retest (weak pullback, not distribution): +0.1 ctx
- Tight retest (within 0.3 ATR): pattern_quality boost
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

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "signals.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS swing_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    type TEXT NOT NULL,
    price REAL NOT NULL,
    timestamp TEXT NOT NULL,
    bar_index INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS structure_shifts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    break_price REAL NOT NULL,
    break_time TEXT NOT NULL,
    retest_price REAL,
    retest_time TEXT,
    signal_generated INTEGER DEFAULT 0
);
"""


class MarketStructureShiftSetup(Setup):
    """Market structure shift (CHoCH / MSS) retest entry detector.

    Identifies a confirmed Change of Character in market structure and waits
    for price to retest the broken level before entering in the new direction.
    Only one signal is emitted per CHoCH event to prevent double-triggering.
    """

    def __init__(
        self,
        retest_proximity_atr: float = 0.5,
        stop_buffer_atr: float = 0.3,
        min_rr: float = 1.5,
        max_choch_age_bars: int = 50,
        db_path: str | None = None,
    ) -> None:
        """Initialize MSS setup.

        Args:
            retest_proximity_atr: How close bar must come to CHoCH level
                (in ATR units) to qualify as a retest.
            stop_buffer_atr: Extra ATR buffer added to stop beyond swing extreme.
            min_rr: Minimum risk:reward ratio to emit a signal.
            max_choch_age_bars: Maximum number of bars to look back for a
                recent CHoCH event.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to the project root.
        """
        self.retest_proximity_atr = retest_proximity_atr
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_choch_age_bars = max_choch_age_bars

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

        # Track which CHoCH price levels have already fired a signal this session
        # so we don't double-trigger the same level.
        self._last_triggered: set[float] = set()

    @property
    def name(self) -> SetupType:
        return SetupType.MARKET_STRUCTURE_SHIFT

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for MSS retest entries.

        Args:
            data: OHLCV DataFrame with structure columns already computed.
                Required: open, high, low, close, volume, atr,
                structure_shift (bool), structure_direction (str),
                last_choch_price (float), swing_high (float), swing_low (float).
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, etc.).
            context: Context dict. Must include 'instrument'. Optional:
                'session', 'regime', 'mtf_confluence'.

        Returns:
            List containing at most one Signal object.
        """
        instrument = context.get("instrument", "ES")

        required = {
            "open", "high", "low", "close", "volume", "atr",
            "structure_shift", "structure_direction", "last_choch_price",
        }
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < 5:
            return []

        # ----------------------------------------------------------------
        # Step 1: Find the most recent CHoCH bar in the lookback window
        # ----------------------------------------------------------------
        lookback = data.iloc[-self.max_choch_age_bars:]
        shift_mask = lookback["structure_shift"].astype(bool)
        if not shift_mask.any():
            return []

        # Most recent CHoCH bar index within the lookback slice
        choch_iloc = int(np.where(shift_mask.values)[0][-1])
        choch_bar = lookback.iloc[choch_iloc]
        choch_ts = lookback.index[choch_iloc]

        choch_price = choch_bar["last_choch_price"]
        if pd.isna(choch_price) or choch_price <= 0:
            return []

        # Direction AFTER the shift
        new_direction = str(choch_bar["structure_direction"])

        # Skip if we already signalled this exact CHoCH level
        if choch_price in self._last_triggered:
            return []

        # ----------------------------------------------------------------
        # Step 2: Scan bars AFTER the CHoCH for a retest
        # ----------------------------------------------------------------
        # Only look at bars that came after the CHoCH event
        post_choch = data.iloc[-(self.max_choch_age_bars - choch_iloc):]
        if len(post_choch) < 2:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()

        signals: list[Signal] = []

        for i in range(len(post_choch)):
            if signals:
                break

            bar = post_choch.iloc[i]
            ts = post_choch.index[i]

            # Skip the CHoCH bar itself — we need a separate retest bar
            if ts == choch_ts:
                continue

            atr_val = bar.get("atr", 0)
            if pd.isna(atr_val) or atr_val <= 0:
                continue

            proximity = self.retest_proximity_atr * atr_val

            if new_direction == "BULLISH":
                sig = self._check_bullish_retest(
                    bar, ts, choch_price, proximity, atr_val,
                    data, post_choch, rolling_avg_vol, levels, context, instrument,
                    choch_ts,
                )
                if sig:
                    signals.append(sig)

            elif new_direction == "BEARISH":
                sig = self._check_bearish_retest(
                    bar, ts, choch_price, proximity, atr_val,
                    data, post_choch, rolling_avg_vol, levels, context, instrument,
                    choch_ts,
                )
                if sig:
                    signals.append(sig)

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "retest_proximity_atr": self.retest_proximity_atr,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "max_choch_age_bars": self.max_choch_age_bars,
        }

    # ------------------------------------------------------------------
    # Retest checkers
    # ------------------------------------------------------------------

    def _check_bullish_retest(
        self,
        bar: pd.Series,
        ts: Any,
        choch_price: float,
        proximity: float,
        atr_val: float,
        full_data: pd.DataFrame,
        post_choch: pd.DataFrame,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
        choch_ts: Any,
    ) -> Signal | None:
        """Check whether this bar is a valid bullish MSS retest entry.

        A bullish retest requires:
        - Bar's low touches within proximity of choch_price (pullback down)
        - Bar's close > choch_price (level held as support)

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of the current bar.
            choch_price: The CHoCH level acting as support.
            proximity: ATR-based proximity threshold for the retest.
            atr_val: Current ATR value.
            full_data: Complete OHLCV DataFrame for swing point lookups.
            post_choch: Bars after the CHoCH event.
            rolling_avg_vol: Pre-computed rolling average volume series.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.
            choch_ts: Timestamp of the CHoCH bar (for logging).

        Returns:
            Signal if all conditions are met, else None.
        """
        low_touch = bar["low"] <= choch_price + proximity
        close_above = bar["close"] > choch_price
        if not (low_touch and close_above):
            return None

        entry = bar["close"]

        # Stop: below the most recent swing low
        swing_stop = self._find_recent_swing_low(full_data)
        if swing_stop is None:
            swing_stop = bar["low"]
        stop = swing_stop - self.stop_buffer_atr * atr_val

        risk = entry - stop
        if risk <= 0:
            return None

        # Target: nearest swing high above entry, minimum 1.5R
        target = self._find_target_above(entry, levels, atr_val, risk)
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = bar["low"] <= choch_price + 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bullish_zone", False))

        scores = self._score(
            retest_price=bar["low"],
            choch_price=choch_price,
            atr_val=atr_val,
            rr=rr,
            bar_volume=bar["volume"],
            avg_vol=avg_vol,
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            direction="BULLISH",
            levels=levels,
            context=context,
        )

        self._last_triggered.add(choch_price)
        self._log_structure_shift(
            instrument, "BULLISH", choch_price, str(choch_ts),
            float(bar["low"]), str(ts),
        )

        notes = (
            f"MSS bullish retest — CHoCH at {choch_price:.2f} now acting as support. "
            f"Bar low {bar['low']:.2f} touched within {abs(bar['low'] - choch_price):.2f} pts "
            f"then closed at {entry:.2f} (held support). "
            f"Stop {stop:.2f} (below swing low {swing_stop:.2f}) → Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG confluence: {has_fvg}. Tight retest: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.MARKET_STRUCTURE_SHIFT,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _check_bearish_retest(
        self,
        bar: pd.Series,
        ts: Any,
        choch_price: float,
        proximity: float,
        atr_val: float,
        full_data: pd.DataFrame,
        post_choch: pd.DataFrame,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
        choch_ts: Any,
    ) -> Signal | None:
        """Check whether this bar is a valid bearish MSS retest entry.

        A bearish retest requires:
        - Bar's high touches within proximity of choch_price (rally up)
        - Bar's close < choch_price (level held as resistance)

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of the current bar.
            choch_price: The CHoCH level acting as resistance.
            proximity: ATR-based proximity threshold for the retest.
            atr_val: Current ATR value.
            full_data: Complete OHLCV DataFrame for swing point lookups.
            post_choch: Bars after the CHoCH event.
            rolling_avg_vol: Pre-computed rolling average volume series.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.
            choch_ts: Timestamp of the CHoCH bar (for logging).

        Returns:
            Signal if all conditions are met, else None.
        """
        high_touch = bar["high"] >= choch_price - proximity
        close_below = bar["close"] < choch_price
        if not (high_touch and close_below):
            return None

        entry = bar["close"]

        # Stop: above most recent swing high
        swing_stop = self._find_recent_swing_high(full_data)
        if swing_stop is None:
            swing_stop = bar["high"]
        stop = swing_stop + self.stop_buffer_atr * atr_val

        risk = stop - entry
        if risk <= 0:
            return None

        # Target: nearest swing low below entry, minimum 1.5R
        target = self._find_target_below(entry, levels, atr_val, risk)
        rr = (entry - target) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = bar["high"] >= choch_price - 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bearish_zone", False))

        scores = self._score(
            retest_price=bar["high"],
            choch_price=choch_price,
            atr_val=atr_val,
            rr=rr,
            bar_volume=bar["volume"],
            avg_vol=avg_vol,
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            direction="BEARISH",
            levels=levels,
            context=context,
        )

        self._last_triggered.add(choch_price)
        self._log_structure_shift(
            instrument, "BEARISH", choch_price, str(choch_ts),
            float(bar["high"]), str(ts),
        )

        notes = (
            f"MSS bearish retest — CHoCH at {choch_price:.2f} now acting as resistance. "
            f"Bar high {bar['high']:.2f} touched within {abs(bar['high'] - choch_price):.2f} pts "
            f"then closed at {entry:.2f} (held resistance). "
            f"Stop {stop:.2f} (above swing high {swing_stop:.2f}) → Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG confluence: {has_fvg}. Tight retest: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.MARKET_STRUCTURE_SHIFT,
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
        retest_price: float,
        choch_price: float,
        atr_val: float,
        rr: float,
        bar_volume: float,
        avg_vol: float,
        tight_retest: bool,
        has_fvg: bool,
        direction: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Compute six-dimension score breakdown.

        Args:
            retest_price: The bar's extreme that touched the CHoCH level
                (low for bullish, high for bearish).
            choch_price: The CHoCH level price.
            atr_val: Current ATR value.
            rr: Risk:reward ratio.
            bar_volume: Volume on the retest bar.
            avg_vol: Rolling average volume.
            tight_retest: Whether the retest came within 0.3 ATR.
            has_fvg: Whether an FVG exists at the retest zone.
            direction: "BULLISH" or "BEARISH".
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Dict with six scoring dimensions, each 0.0–1.0.
        """
        # -- Pattern quality --
        # Base: 0.7; boost for FVG presence; boost for tight retest
        pattern = 0.7
        if has_fvg:
            pattern = 0.9
        elif tight_retest:
            pattern = min(1.0, pattern + 0.1)
        pattern = min(1.0, pattern)

        # -- Level confluence --
        confluence = self._level_confluence(choch_price, levels, atr_val)

        # -- Volume confirmation --
        # On a retest/pullback, LOWER volume = healthy, not distribution.
        # Volume below average on the retest bar is a positive sign.
        vol_ratio = bar_volume / avg_vol if avg_vol > 0 else 1.0
        if vol_ratio < 1.0:
            # Low volume retest — ideal
            volume = min(1.0, 0.7 + (1.0 - vol_ratio) * 0.3)
        else:
            # High volume on the retest may indicate distribution
            volume = max(0.2, 0.7 - (vol_ratio - 1.0) * 0.3)
        volume = min(1.0, volume)

        # -- Context alignment --
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        # Low-volume pullback confirmation
        if vol_ratio < 1.0:
            ctx += 0.1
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

    def _find_recent_swing_low(
        self, data: pd.DataFrame, lookback: int = 20
    ) -> float | None:
        """Find the most recent swing low in the lookback window.

        Args:
            data: Full OHLCV DataFrame with swing_low column.
            lookback: Number of bars to look back.

        Returns:
            The swing low price, or None if none found.
        """
        if "swing_low" not in data.columns:
            return None
        recent = data["swing_low"].iloc[-lookback:]
        valid = recent.dropna()
        if valid.empty:
            return None
        return float(valid.iloc[-1])

    def _find_recent_swing_high(
        self, data: pd.DataFrame, lookback: int = 20
    ) -> float | None:
        """Find the most recent swing high in the lookback window.

        Args:
            data: Full OHLCV DataFrame with swing_high column.
            lookback: Number of bars to look back.

        Returns:
            The swing high price, or None if none found.
        """
        if "swing_high" not in data.columns:
            return None
        recent = data["swing_high"].iloc[-lookback:]
        valid = recent.dropna()
        if valid.empty:
            return None
        return float(valid.iloc[-1])

    def _find_target_above(
        self,
        entry: float,
        levels: dict[str, float],
        atr: float,
        risk: float,
    ) -> float:
        """Find the nearest target level above entry for a long trade.

        Checks key levels first, then falls back to min_rr multiple of risk.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Dollar risk (entry - stop) in points.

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
            # Only use if it provides at least min_rr
            if (nearest - entry) / risk >= self.min_rr:
                return nearest
        return entry + risk * self.min_rr

    def _find_target_below(
        self,
        entry: float,
        levels: dict[str, float],
        atr: float,
        risk: float,
    ) -> float:
        """Find the nearest target level below entry for a short trade.

        Checks key levels first, then falls back to min_rr multiple of risk.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Dollar risk (stop - entry) in points.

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
        """Score how many key levels are near the given price.

        Args:
            price: Price to check (the CHoCH level).
            levels: Key levels dict.
            atr: ATR value for proximity threshold.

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
                conn.executescript(_SCHEMA)
        except Exception:
            logger.debug("MarketStructureShift: failed to init DB", exc_info=True)

    def _connect(self) -> sqlite3.Connection:
        """Open a WAL-mode SQLite connection.

        Returns:
            Open sqlite3.Connection.
        """
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _log_structure_shift(
        self,
        symbol: str,
        direction: str,
        break_price: float,
        break_time: str,
        retest_price: float,
        retest_time: str,
    ) -> None:
        """Persist a detected structure shift and retest to SQLite.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).
            direction: "BULLISH" or "BEARISH".
            break_price: CHoCH break level price.
            break_time: ISO timestamp of the CHoCH bar.
            retest_price: Price at which the retest occurred.
            retest_time: ISO timestamp of the retest bar.
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO structure_shifts
                        (symbol, direction, break_price, break_time,
                         retest_price, retest_time, signal_generated)
                    VALUES (?, ?, ?, ?, ?, ?, 1)
                    """,
                    (symbol, direction, break_price, break_time,
                     retest_price, retest_time),
                )
        except Exception:
            logger.debug(
                "MarketStructureShift: failed to log structure shift", exc_info=True
            )

    def log_swing_point(
        self,
        symbol: str,
        point_type: str,
        price: float,
        timestamp: str,
        bar_index: int,
    ) -> None:
        """Persist a swing point to SQLite (called externally by the data layer).

        Args:
            symbol: Instrument symbol.
            point_type: "HIGH" or "LOW".
            price: Swing point price.
            timestamp: ISO timestamp string.
            bar_index: Sequential bar index.
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO swing_points
                        (symbol, type, price, timestamp, bar_index)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (symbol, point_type, price, timestamp, bar_index),
                )
        except Exception:
            logger.debug(
                "MarketStructureShift: failed to log swing point", exc_info=True
            )
