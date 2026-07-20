"""Inverse Fair Value Gap (IFVG) Setup — trade mitigated FVGs that flip polarity.

STATUS: PARTIALLY DISABLED (2026-03-18)
ES: PF=1.55, 43 trades (ENABLED — profitable, 34.9% WR but high avg win/loss)
NQ: PF=0.84, 43 trades (DISABLED — consecutive losses too high, 13-loss streak)
GC: PF=2.09, 38 trades (ENABLED — strong performer)
NQ IFVG fires on fast NQ moves where the mitigated gap is often invalidated quickly.
Add NQ-specific momentum filter before re-enabling.

Detection logic:
1. Call detect_fvgs() to get all zones including filled (mitigated) ones.
2. Identify MITIGATED FVGs: zone.filled=True.
   - Mitigated BULLISH FVG  → becomes BEARISH IFVG (acts as resistance).
   - Mitigated BEARISH FVG  → becomes BULLISH IFVG (acts as support).
3. When price retests the IFVG zone with a reaction, generate a signal:
   - Bearish IFVG (ex-bullish): price retraces UP into zone + closes below midpoint
     → SHORT at midpoint of original zone.
   - Bullish IFVG (ex-bearish): price retraces DOWN into zone + closes above midpoint
     → LONG at midpoint of original zone.
4. Entry: midpoint of IFVG zone.
5. Stop: beyond far side of zone + stop_buffer_atr * ATR.
6. Target: 1.5R minimum, nearest key level preferred.

SQLite zone log: ifvg_zones table tracks mitigated zones, original direction,
mitigation timing, and how many signals each has generated.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from src.indicators.fvg import (
    ConfluenceRecord,
    FVGZone,
    MTF_WEIGHT,
    detect_fvgs,
    detect_fvgs_mtf,
    find_mtf_confluence,
)
from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)


class InverseFVGSetup(Setup):
    """Inverse FVG detector — entries at mitigated FVG zones that flip polarity.

    An Inverse Fair Value Gap (IFVG) forms when price fully trades through
    an existing FVG zone, inverting its role: a previously bullish gap that
    price closes below becomes resistance; a previously bearish gap that
    price closes above becomes support.

    When price later retraces back into the IFVG zone and shows a reaction,
    this setup generates a counter-trend signal with the midpoint as entry.

    Attributes:
        stop_buffer_atr: How far beyond the far side of the zone to place
            the stop, in ATR units.
        min_rr: Minimum risk:reward ratio required to emit a signal.
        max_age: Maximum bar age before an FVG zone is treated as too old
            to generate IFVG signals.
        db_path: Optional path to SQLite database for IFVG zone persistence.
    """

    def __init__(
        self,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        max_age: int = 100,
        db_path: str | None = None,
    ) -> None:
        """Initialize the InverseFVGSetup.

        Args:
            stop_buffer_atr: Stop placed this many ATR beyond the far edge
                of the IFVG zone.
            min_rr: Minimum risk:reward ratio. Signals below this are dropped.
            max_age: FVG zones older than this many bars are ignored even
                after mitigation.
            db_path: Optional filesystem path to SQLite database. When
                provided, each IFVG zone is persisted and signal_count
                is incremented on each signal emitted.
        """
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_age = max_age
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

        if db_path is not None:
            self._init_db(db_path)

    @property
    def name(self) -> SetupType:
        """Return the setup type identifier."""
        return SetupType.INVERSE_FVG

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for inverse FVG retest setups.

        Retrieves all FVG zones (including filled), filters for mitigated ones,
        then checks whether current price is retesting the zone boundary with
        an appropriate reaction candle.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex and an
                ``atr`` column. Required columns:
                ``open``, ``high``, ``low``, ``close``, ``volume``, ``atr``.
            levels: Key levels dict — keys used: ``pdh``, ``pdl``, ``pdc``,
                ``onh``, ``onl``.
            context: Must include ``instrument``. Optional keys:
                ``session``, ``regime``, ``mtf_confluence``.

        Returns:
            List of at most one Signal. Returns empty list when required
            columns are missing or no qualifying retest is found.
        """
        instrument = context.get("instrument", "ES")

        required = {"open", "high", "low", "close", "volume", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < 5:
            return []

        regime = context.get("regime", "")
        if regime in ("CHOPPY",):
            return []

        atr_current = float(data["atr"].iloc[-1])
        if atr_current <= 0:
            return []

        # --- Multi-timeframe FVG detection (IFVG needs filled zones) ---
        zones_by_tf = detect_fvgs_mtf(data, instrument=instrument, max_age=self.max_age)

        # Confluence applies to original zones before mitigation
        all_zones_by_tf = zones_by_tf
        confluence_records = find_mtf_confluence(all_zones_by_tf)
        confluence_map: dict[tuple[float, float, str, str], ConfluenceRecord] = {}
        for rec in confluence_records:
            key = (rec.zone.start_price, rec.zone.end_price, rec.zone.direction, rec.zone.timeframe)
            confluence_map[key] = rec

        # Collect mitigated (filled) zones across all timeframes
        all_mitigated: list[FVGZone] = []
        for tf_zones in zones_by_tf.values():
            all_mitigated.extend(z for z in tf_zones if z.filled)

        if not all_mitigated:
            return []

        # Persist 5m IFVG zones (preserves existing behaviour)
        mitigated_5m = [z for z in zones_by_tf.get("5m", []) if z.filled]
        if self._conn is not None and mitigated_5m:
            self._store_ifvg_zones(mitigated_5m, instrument, data)

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        # Iterate in priority order: higher TF first
        tf_order = ["4h", "2h", "1h", "30m", "15m", "5m"]
        for tf in tf_order:
            if signals:
                break
            tf_weight = MTF_WEIGHT.get(tf, 1.0)
            mitigated = [z for z in zones_by_tf.get(tf, []) if z.filled]

            for zone in mitigated:
                if signals:
                    break

                if zone.fill_index is None:
                    continue

                # Skip if zone is too old
                if zone.fill_index > self.max_age + zone.bar_index:
                    continue

                # For HTF zones find the 5m bar index corresponding to fill timestamp
                if tf == "5m":
                    search_start = zone.fill_index + 1
                else:
                    search_start_arr = data.index.searchsorted(zone.timestamp)
                    search_start = int(search_start_arr)
                    if search_start >= len(data):
                        continue

                search_end = len(data)

                # Confluence info for scoring
                conf_key = (zone.start_price, zone.end_price, zone.direction, zone.timeframe)
                conf_rec = confluence_map.get(conf_key)
                conf_level = conf_rec.confluence_level if conf_rec is not None else ""

                zone_context = dict(context)
                zone_context["fvg_timeframe"] = tf
                zone_context["fvg_tf_weight"] = tf_weight
                if conf_rec is not None:
                    zone_context["fvg_confluence_level"] = conf_level
                    zone_context["fvg_overlapping_tfs"] = conf_rec.overlapping_timeframes

                for j in range(search_start, search_end):
                    bar = data.iloc[j]
                    ts = data.index[j]
                    atr_val = float(bar.get("atr", atr_current))
                    if atr_val <= 0:
                        atr_val = atr_current
                    avg_vol = float(rolling_avg_vol.iloc[j])
                    if np.isnan(avg_vol) or avg_vol <= 0:
                        avg_vol = float(bar["volume"])

                    sig = self._evaluate_ifvg(
                        zone=zone, bar=bar, ts=ts,
                        atr=atr_val, avg_vol=avg_vol,
                        instrument=instrument, levels=levels, context=zone_context,
                    )
                    if sig is not None:
                        signals.append(sig)
                        if self._conn is not None and tf == "5m":
                            self._increment_signal_count(zone, instrument, data)
                        break  # One signal per zone, first retest only

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup.

        Returns:
            Dict with all tunable parameters used by the backtester.
        """
        return {
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "max_age": self.max_age,
        }

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def _evaluate_ifvg(
        self,
        zone: FVGZone,
        bar: pd.Series,
        ts: Any,
        atr: float,
        avg_vol: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Evaluate one mitigated FVG zone for an IFVG retest signal.

        Polarity inversion logic:
        - Original BULLISH FVG (start_price=lower, end_price=upper), mitigated
          when price closed below start_price → now acts as BEARISH resistance.
          Signal: price retracing UP into zone (bar.high >= start_price AND
          bar.close <= end_price) AND close below midpoint → SHORT.

        - Original BEARISH FVG (start_price=upper, end_price=lower), mitigated
          when price closed above start_price → now acts as BULLISH support.
          Signal: price retracing DOWN into zone (bar.low <= end_price AND
          bar.close >= start_price) AND close above midpoint → LONG.

        Args:
            zone: A mitigated FVGZone (zone.filled=True).
            bar: Current bar as pandas Series.
            ts: Bar timestamp.
            atr: Current ATR value.
            avg_vol: Rolling 20-bar average volume.
            instrument: Contract symbol.
            levels: Key levels dict.
            context: Signal context dict.

        Returns:
            Signal if retest conditions met and R:R is acceptable, else None.
        """
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        midpoint = zone.midpoint

        if zone.direction == "BULLISH":
            # Original bullish FVG: start_price = lower boundary (candle1_high)
            #                       end_price   = upper boundary (candle3_low)
            # After mitigation (price closed below start_price):
            # Zone now acts as BEARISH resistance.
            # Retest: price rallies UP into the zone.
            #   bar.high >= start_price  (entered lower boundary from below)
            #   bar.close <= end_price   (still within or below upper boundary)
            #   bar.close <= midpoint    (bearish reaction — closed below midpoint)
            if bar_high >= zone.start_price and bar_close <= zone.end_price:
                if bar_close <= midpoint:
                    return self._build_short(
                        ts=ts, bar=bar, zone=zone, atr=atr,
                        avg_vol=avg_vol, instrument=instrument,
                        levels=levels, context=context,
                    )

        else:
            # Original bearish FVG: start_price = upper boundary (candle1_low)
            #                       end_price   = lower boundary (candle3_high)
            # After mitigation (price closed above start_price):
            # Zone now acts as BULLISH support.
            # Retest: price pulls back DOWN into the zone.
            #   bar.low  <= end_price    (entered lower boundary from above)
            #   bar.close >= start_price (still within or above upper boundary)
            #   bar.close >= midpoint    (bullish reaction — closed above midpoint)
            if bar_low <= zone.end_price and bar_close >= zone.start_price:
                if bar_close >= midpoint:
                    return self._build_long(
                        ts=ts, bar=bar, zone=zone, atr=atr,
                        avg_vol=avg_vol, instrument=instrument,
                        levels=levels, context=context,
                    )

        return None

    # ------------------------------------------------------------------
    # Signal builders
    # ------------------------------------------------------------------

    def _build_long(
        self,
        ts: Any,
        bar: pd.Series,
        zone: FVGZone,
        atr: float,
        avg_vol: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Build a LONG signal for a bullish IFVG retest.

        Entry at zone midpoint. Stop below the far (lower) side of the zone
        (end_price for a bearish original FVG) plus a buffer.

        Args:
            ts: Bar timestamp.
            bar: Current bar as pandas Series.
            zone: The mitigated FVGZone (original direction = BEARISH).
            atr: Current ATR value.
            avg_vol: Rolling average volume baseline.
            instrument: Contract symbol.
            levels: Key levels dict.
            context: Signal context dict.

        Returns:
            Signal if risk/reward is acceptable, else None.
        """
        entry = zone.midpoint
        # For ex-bearish FVG: end_price is the lower boundary (candle3_high)
        # Stop goes below the lower boundary with buffer
        stop = zone.end_price - self.stop_buffer_atr * atr
        risk = entry - stop
        if risk <= 0:
            return None

        target = self._find_target_above(levels, atr, entry, risk)
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        bar_vol = float(bar["volume"])
        scores = self._score(
            zone=zone, atr=atr, rr=rr,
            bar_volume=bar_vol, avg_volume=avg_vol,
            levels=levels, context=context,
        )

        tf = context.get("fvg_timeframe", zone.timeframe)
        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.INVERSE_FVG,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context={**context, "fvg_timeframe": tf},
            notes=(
                f"IFVG ({tf}) LONG at {entry:.2f} — ex-bearish FVG "
                f"{zone.end_price:.2f}–{zone.start_price:.2f} "
                f"({zone.size:.2f} pts) flipped to bullish IFVG after mitigation at bar {zone.fill_index}. "
                f"Price retesting zone; entry at midpoint {entry:.2f}. "
                f"Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'N/A')}"
            ),
        )

    def _build_short(
        self,
        ts: Any,
        bar: pd.Series,
        zone: FVGZone,
        atr: float,
        avg_vol: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Build a SHORT signal for a bearish IFVG retest.

        Entry at zone midpoint. Stop above the far (upper) side of the zone
        (end_price for a bullish original FVG) plus a buffer.

        Args:
            ts: Bar timestamp.
            bar: Current bar as pandas Series.
            zone: The mitigated FVGZone (original direction = BULLISH).
            atr: Current ATR value.
            avg_vol: Rolling average volume baseline.
            instrument: Contract symbol.
            levels: Key levels dict.
            context: Signal context dict.

        Returns:
            Signal if risk/reward is acceptable, else None.
        """
        entry = zone.midpoint
        # For ex-bullish FVG: end_price is the upper boundary (candle3_low)
        # Stop goes above the upper boundary with buffer
        stop = zone.end_price + self.stop_buffer_atr * atr
        risk = stop - entry
        if risk <= 0:
            return None

        target = self._find_target_below(levels, atr, entry, risk)
        rr = (entry - target) / risk
        if rr < self.min_rr:
            return None

        bar_vol = float(bar["volume"])
        scores = self._score(
            zone=zone, atr=atr, rr=rr,
            bar_volume=bar_vol, avg_volume=avg_vol,
            levels=levels, context=context,
        )

        tf = context.get("fvg_timeframe", zone.timeframe)
        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.INVERSE_FVG,
            direction=Direction.SHORT,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context={**context, "fvg_timeframe": tf},
            notes=(
                f"IFVG ({tf}) SHORT at {entry:.2f} — ex-bullish FVG "
                f"{zone.start_price:.2f}–{zone.end_price:.2f} "
                f"({zone.size:.2f} pts) flipped to bearish IFVG after mitigation at bar {zone.fill_index}. "
                f"Price retesting zone; entry at midpoint {entry:.2f}. "
                f"Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'N/A')}"
            ),
        )

    # ------------------------------------------------------------------
    # Target helpers
    # ------------------------------------------------------------------

    def _find_target_above(
        self,
        levels: dict[str, float],
        atr: float,
        entry: float,
        risk: float,
    ) -> float:
        """Find the nearest key level above entry suitable as a profit target.

        Args:
            levels: Key levels dict.
            atr: Current ATR value.
            entry: Entry price.
            risk: Risk in points (entry - stop).

        Returns:
            Target price above entry, at least min_rr * risk away.
        """
        candidates: list[float] = []
        for key in ("pdh", "onh", "or_high"):
            val = levels.get(key)
            if val is not None and val > entry + 0.5 * atr:
                candidates.append(float(val))
        if candidates:
            nearest = min(candidates)
            if (nearest - entry) / risk >= self.min_rr:
                return nearest
        return entry + risk * self.min_rr

    def _find_target_below(
        self,
        levels: dict[str, float],
        atr: float,
        entry: float,
        risk: float,
    ) -> float:
        """Find the nearest key level below entry suitable as a profit target.

        Args:
            levels: Key levels dict.
            atr: Current ATR value.
            entry: Entry price.
            risk: Risk in points (stop - entry).

        Returns:
            Target price below entry, at least min_rr * risk away.
        """
        candidates: list[float] = []
        for key in ("pdl", "onl", "or_low"):
            val = levels.get(key)
            if val is not None and val < entry - 0.5 * atr:
                candidates.append(float(val))
        if candidates:
            nearest = max(candidates)
            if (entry - nearest) / risk >= self.min_rr:
                return nearest
        return entry - risk * self.min_rr

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        zone: FVGZone,
        atr: float,
        rr: float,
        bar_volume: float,
        avg_volume: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Compute the 6-dimension score breakdown for this IFVG signal.

        Scoring rationale:
        - Pattern quality: based on zone size relative to ATR (larger = cleaner).
        - Level confluence: how many key levels overlap with the IFVG zone.
        - Volume confirmation: trigger bar volume vs 20-bar average.
        - Context alignment: session (NY_OPEN/AFTERNOON boost) + regime fit.
        - Risk/reward: linear mapping, capped at 1.0 for 3R or better.
        - MTF confluence: from context dict.

        Args:
            zone: The mitigated FVGZone.
            atr: Current ATR value.
            rr: Calculated risk:reward ratio.
            bar_volume: Volume on the trigger bar.
            avg_volume: Rolling average volume baseline.
            levels: Key levels dict.
            context: Signal context dict.

        Returns:
            Dict with keys: pattern_quality, level_confluence,
            volume_confirmation, context_alignment, risk_reward,
            mtf_confluence. All values in [0.0, 1.0].
        """
        # Pattern quality: zone size vs ATR, boosted for larger zones
        pattern = 0.5
        if atr > 0:
            size_ratio = zone.size / atr
            pattern = min(1.0, 0.5 + min(0.5, size_ratio * 0.5))

        # Level confluence
        confluence = self._level_confluence(zone.midpoint, levels, atr)

        # Volume confirmation
        vol_ratio = bar_volume / avg_volume if avg_volume > 0 else 1.0
        volume = min(1.0, vol_ratio / 1.5)

        # Context alignment
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        # IFVG is a counter-trend tool — slight bonus in ranging regime
        regime = context.get("regime", "")
        if regime in ("RANGING",):
            ctx = min(1.0, ctx + 0.1)
        ctx = min(1.0, ctx)

        rr_score = min(1.0, rr / 3.0)

        # MTF confluence: prefer zone-level confluence detected by find_mtf_confluence(),
        # then fall back to the legacy context key for backward compatibility.
        fvg_conf_level = context.get("fvg_confluence_level", "")
        if fvg_conf_level == "STRONG_MTF_CONFLUENCE":
            mtf = 1.0
        elif fvg_conf_level == "MTF_CONFLUENCE":
            mtf = 0.8
        else:
            mtf = self._mtf_score(context)

        # Apply timeframe weight multiplier: higher-TF zones get boosted scores.
        tf_weight = float(context.get("fvg_tf_weight", 1.0))
        pattern = min(1.0, pattern * tf_weight)
        confluence = min(1.0, confluence * tf_weight)

        return {
            "pattern_quality": round(pattern, 4),
            "level_confluence": round(confluence, 4),
            "volume_confirmation": round(volume, 4),
            "context_alignment": round(ctx, 4),
            "risk_reward": round(rr_score, 4),
            "mtf_confluence": round(mtf, 4),
        }

    def _level_confluence(
        self, price: float, levels: dict[str, float], atr: float
    ) -> float:
        """Score level confluence at a given price.

        Args:
            price: Price to check against key levels.
            levels: Key levels dict.
            atr: Current ATR for proximity threshold.

        Returns:
            Confluence score in [0.0, 1.0].
        """
        if atr <= 0:
            return 0.3
        count = sum(
            1 for k in ("pdh", "pdl", "pdc", "onh", "onl")
            if levels.get(k) is not None and abs(price - levels[k]) <= 0.5 * atr
        )
        return min(1.0, 0.3 + count * 0.2)

    def _mtf_score(self, context: dict[str, Any]) -> float:
        """Return MTF confluence score from context.

        Args:
            context: Signal context dict with optional ``mtf_confluence`` key.

        Returns:
            MTF score in [0.0, 1.0].
        """
        mtf = context.get("mtf_confluence", "WEAK")
        return {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}.get(
            mtf, 0.4
        )

    # ------------------------------------------------------------------
    # SQLite persistence
    # ------------------------------------------------------------------

    def _init_db(self, db_path: str) -> None:
        """Initialize the SQLite database and create the ifvg_zones table.

        Args:
            db_path: Filesystem path to the SQLite database file.
        """
        try:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS ifvg_zones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT DEFAULT '5m',
                    direction TEXT NOT NULL,
                    top_price REAL NOT NULL,
                    bottom_price REAL NOT NULL,
                    mitigation_time TEXT NOT NULL,
                    mitigation_bar INTEGER NOT NULL,
                    original_direction TEXT NOT NULL,
                    status TEXT DEFAULT 'ACTIVE',
                    signal_count INTEGER DEFAULT 0
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ifvg_symbol_bar "
                "ON ifvg_zones (symbol, mitigation_bar)"
            )
            self._conn.commit()
            logger.debug("IFVG zone DB initialised at %s", db_path)
        except sqlite3.Error:
            logger.exception("Failed to initialise IFVG zone DB at %s", db_path)
            self._conn = None

    def _store_ifvg_zones(
        self,
        mitigated_zones: list[FVGZone],
        symbol: str,
        data: pd.DataFrame,
    ) -> None:
        """Persist newly mitigated FVG zones as IFVG records.

        Skips zones that already exist, identified by symbol + mitigation_bar.

        Args:
            mitigated_zones: Filtered list of FVGZone objects with filled=True.
            symbol: Instrument symbol (e.g. 'ES').
            data: Source OHLCV DataFrame (used for timestamp lookup).
        """
        if self._conn is None:
            return

        try:
            existing = set(
                self._conn.execute(
                    "SELECT mitigation_bar FROM ifvg_zones WHERE symbol = ?",
                    (symbol,),
                ).fetchall()
            )
        except sqlite3.Error:
            logger.exception("Failed to query existing IFVG zones")
            return

        rows: list[tuple] = []
        for zone in mitigated_zones:
            fill_bar = zone.fill_index
            if fill_bar is None:
                continue
            if (fill_bar,) in existing:
                continue

            # IFVG direction is inverted from original
            ifvg_direction = "BEARISH" if zone.direction == "BULLISH" else "BULLISH"

            # Top/bottom based on original zone boundaries
            if zone.direction == "BULLISH":
                top_price = zone.end_price    # candle3_low = upper boundary
                bottom_price = zone.start_price  # candle1_high = lower boundary
            else:
                top_price = zone.start_price  # candle1_low = upper boundary
                bottom_price = zone.end_price  # candle3_high = lower boundary

            # Mitigation timestamp
            if 0 <= fill_bar < len(data):
                mitigation_time = str(data.index[fill_bar])
            else:
                mitigation_time = str(zone.timestamp)

            rows.append((
                symbol,
                zone.timeframe,
                ifvg_direction,
                top_price,
                bottom_price,
                mitigation_time,
                fill_bar,
                zone.direction,   # original_direction
                "ACTIVE",
                0,                # signal_count
            ))

        if not rows:
            return

        try:
            self._conn.executemany(
                """
                INSERT INTO ifvg_zones
                    (symbol, timeframe, direction, top_price, bottom_price,
                     mitigation_time, mitigation_bar, original_direction,
                     status, signal_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            logger.debug("Stored %d new IFVG zone(s) for %s", len(rows), symbol)
        except sqlite3.Error:
            logger.exception("Failed to store IFVG zones for %s", symbol)

    def _increment_signal_count(
        self,
        zone: FVGZone,
        symbol: str,
        data: pd.DataFrame,
    ) -> None:
        """Increment the signal_count for a matched IFVG zone in the DB.

        Args:
            zone: The FVGZone that generated a signal.
            symbol: Instrument symbol.
            data: Source OHLCV DataFrame (used only for index lookup).
        """
        if self._conn is None or zone.fill_index is None:
            return
        try:
            self._conn.execute(
                "UPDATE ifvg_zones SET signal_count = signal_count + 1 "
                "WHERE symbol = ? AND mitigation_bar = ?",
                (symbol, zone.fill_index),
            )
            self._conn.commit()
        except sqlite3.Error:
            logger.exception(
                "Failed to increment signal_count for IFVG zone bar=%d symbol=%s",
                zone.fill_index, symbol,
            )

    def close(self) -> None:
        """Close the SQLite connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
