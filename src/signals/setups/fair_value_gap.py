"""Fair Value Gap Setup — entry at 50% midpoint of an untouched FVG zone.

Detection logic:
1. Call detect_fvgs() to identify all FVG zones in the lookback window.
2. Filter zones whose size is >= min_gap_atr * ATR(14).
3. For active bullish FVGs: detect when price retraces DOWN into the zone
   (any of last 3 bars touched or entered) — generate LONG at midpoint.
4. For active bearish FVGs: detect when price retraces UP into the zone
   — generate SHORT at midpoint.
5. Stop: beyond bottom/top of gap + stop_buffer_atr * ATR.
6. Target: nearest key level or minimum 1.5R.

SQLite zone log: fvg_zones table tracks every detected zone, its boundaries,
volume ratio on creation, and mitigation status.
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


class FairValueGapSetup(Setup):
    """Comprehensive FVG detector with zone lifecycle tracking and SQLite storage.

    Enters at the 50% midpoint of an untouched fair value gap zone when
    price retraces into it, providing an optimal fill entry with a
    well-defined stop beyond the gap boundary.

    Attributes:
        min_gap_atr: Minimum zone size as a fraction of ATR(14). Zones
            smaller than this are noise and are skipped.
        stop_buffer_atr: How far beyond the gap boundary to place the stop,
            in ATR units.
        min_rr: Minimum risk:reward ratio required to emit a signal.
        max_age: Maximum bar age before an FVG zone is considered expired.
        db_path: Optional path to SQLite database for zone persistence.
    """

    def __init__(
        self,
        min_gap_atr: float = 0.05,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        max_age: int = 100,
        db_path: str | None = None,
    ) -> None:
        """Initialize the FairValueGapSetup.

        Args:
            min_gap_atr: Minimum FVG size as multiple of ATR(14). Zones
                smaller than this fraction of ATR are filtered out.
            stop_buffer_atr: Stop is placed this many ATR beyond the gap
                boundary (below for LONG, above for SHORT).
            min_rr: Minimum risk:reward ratio. Signals below this are dropped.
            max_age: FVG zones older than this many bars are expired.
            db_path: Optional filesystem path to SQLite database. When
                provided, each newly detected FVG zone is persisted.
        """
        self.min_gap_atr = min_gap_atr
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
        return SetupType.FAIR_VALUE_GAP

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for fair value gap entry setups.

        Calls detect_fvgs() on the full OHLCV DataFrame, filters zones
        by minimum size and active status, then checks whether any of the
        last three bars have price that touched or entered each zone.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex and an
                ``atr`` column (ATR-14). Columns required:
                ``open``, ``high``, ``low``, ``close``, ``volume``, ``atr``.
            levels: Key levels dict — keys used: ``pdh``, ``pdl``, ``pdc``,
                ``onh``, ``onl``.
            context: Must include ``instrument``. Optional keys:
                ``session``, ``regime``, ``mtf_confluence``.

        Returns:
            List of at most one Signal. Returns empty list when required
            columns are missing or no qualifying setup is found.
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

        min_zone_size = self.min_gap_atr * atr_current

        # --- Multi-timeframe FVG detection ---
        zones_by_tf = detect_fvgs_mtf(data, instrument=instrument, max_age=self.max_age)
        confluence_records = find_mtf_confluence(zones_by_tf)

        # Build a lookup: zone id → ConfluenceRecord for fast access during scoring.
        # Use (start_price, end_price, direction, timeframe) as a surrogate key.
        confluence_map: dict[tuple[float, float, str, str], ConfluenceRecord] = {}
        for rec in confluence_records:
            key = (rec.zone.start_price, rec.zone.end_price, rec.zone.direction, rec.zone.timeframe)
            confluence_map[key] = rec

        # Persist newly detected 5m zones before filtering (preserves existing behaviour).
        if self._conn is not None:
            self._store_zones(zones_by_tf.get("5m", []), instrument, data)

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        # Iterate timeframes in priority order (higher TF first for stronger signals).
        tf_order = ["4h", "2h", "1h", "30m", "15m", "5m"]
        for tf in tf_order:
            if signals:
                break
            zones = zones_by_tf.get(tf, [])
            tf_weight = MTF_WEIGHT.get(tf, 1.0)

            for zone in zones:
                if signals:
                    break

                # Only active zones
                if zone.expired:
                    continue

                # Size filter (applied on 5m ATR as common reference)
                if zone.size < min_zone_size:
                    continue

                # For higher-TF zones, bar_index refers to bars in the RESAMPLED df.
                # We need to scan the base 5m data for the actual retest bar.
                # Use the zone's timestamp to find the equivalent 5m bar index.
                if tf == "5m":
                    search_start = zone.bar_index + 2
                else:
                    # Find the first 5m bar at or after the HTF zone's formation timestamp.
                    search_start_arr = data.index.searchsorted(zone.timestamp)
                    search_start = int(search_start_arr)
                    if search_start >= len(data):
                        continue

                search_end = len(data)
                if zone.filled and zone.fill_index is not None and tf == "5m":
                    search_end = min(search_end, zone.fill_index + 1)

                # Confluence level for this zone
                conf_key = (zone.start_price, zone.end_price, zone.direction, zone.timeframe)
                conf_rec = confluence_map.get(conf_key)
                conf_level = conf_rec.confluence_level if conf_rec is not None else ""

                # Build a context copy that carries MTF info for _score()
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

                    if zone.direction == "BULLISH":
                        # Touch from above: low enters gap AND close stays above gap bottom
                        if float(bar["low"]) <= zone.end_price and float(bar["close"]) >= zone.start_price:
                            sig = self._build_long(ts, bar, zone, atr_val, avg_vol,
                                                   instrument, levels, zone_context)
                            if sig is not None:
                                signals.append(sig)
                                break
                    else:
                        # Touch from below: high enters gap AND close stays below gap top
                        if float(bar["high"]) >= zone.end_price and float(bar["close"]) <= zone.start_price:
                            sig = self._build_short(ts, bar, zone, atr_val, avg_vol,
                                                    instrument, levels, zone_context)
                            if sig is not None:
                                signals.append(sig)
                                break

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup.

        Returns:
            Dict with all tunable parameters used by the backtester.
        """
        return {
            "min_gap_atr": self.min_gap_atr,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "max_age": self.max_age,
        }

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
        """Build a LONG signal for a bullish FVG touch.

        Entry at zone midpoint. Stop below zone bottom (start_price) with
        a buffer of stop_buffer_atr * ATR.

        Args:
            ts: Bar timestamp.
            bar: Current bar as pandas Series.
            zone: The FVGZone being traded.
            atr: Current ATR value.
            avg_vol: Rolling 20-bar average volume.
            instrument: Contract symbol.
            levels: Key levels dict.
            context: Signal context dict.

        Returns:
            Signal if risk/reward is acceptable, else None.
        """
        entry = zone.midpoint
        # Stop below the bottom of the gap (start_price for bullish) with buffer
        stop = zone.start_price - self.stop_buffer_atr * atr
        risk = entry - stop
        if risk <= 0:
            return None

        target = self._find_target_above(bar, levels, atr, entry, risk)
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
            setup_type=SetupType.FAIR_VALUE_GAP,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context={**context, "fvg_timeframe": tf},
            notes=(
                f"FVG ({tf}) LONG at {entry:.2f} — bullish fair value gap "
                f"{zone.start_price:.2f}–{zone.end_price:.2f} "
                f"({zone.size:.2f} pts, {zone.size / atr:.1f}x ATR). "
                f"Price retraced into gap; entry at 50% midpoint {entry:.2f}. "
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
        """Build a SHORT signal for a bearish FVG touch.

        Entry at zone midpoint. Stop above zone top (start_price) with
        a buffer of stop_buffer_atr * ATR.

        Args:
            ts: Bar timestamp.
            bar: Current bar as pandas Series.
            zone: The FVGZone being traded.
            atr: Current ATR value.
            avg_vol: Rolling 20-bar average volume.
            instrument: Contract symbol.
            levels: Key levels dict.
            context: Signal context dict.

        Returns:
            Signal if risk/reward is acceptable, else None.
        """
        entry = zone.midpoint
        # Stop above the top of the gap (start_price for bearish) with buffer
        stop = zone.start_price + self.stop_buffer_atr * atr
        risk = stop - entry
        if risk <= 0:
            return None

        target = self._find_target_below(bar, levels, atr, entry, risk)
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
            setup_type=SetupType.FAIR_VALUE_GAP,
            direction=Direction.SHORT,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context={**context, "fvg_timeframe": tf},
            notes=(
                f"FVG ({tf}) SHORT at {entry:.2f} — bearish fair value gap "
                f"{zone.end_price:.2f}–{zone.start_price:.2f} "
                f"({zone.size:.2f} pts, {zone.size / atr:.1f}x ATR). "
                f"Price retraced into gap; entry at 50% midpoint {entry:.2f}. "
                f"Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
                f"Regime: {context.get('regime', 'N/A')}"
            ),
        )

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
        """Compute the 6-dimension score breakdown for this signal.

        Args:
            zone: The FVGZone being evaluated.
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
        # Pattern quality: base 0.5, boosted by zone size relative to ATR
        pattern = 0.5
        if atr > 0:
            size_ratio = zone.size / atr
            # FVG size > 0.5 ATR gets a +0.2 boost
            if size_ratio >= 0.5:
                pattern = min(1.0, pattern + 0.2)
            # Additional quality from size magnitude (capped at 1x ATR = 1.0)
            pattern = min(1.0, pattern + min(0.3, size_ratio * 0.3))

        # Level confluence: check zone midpoint against key levels
        confluence = self._level_confluence(zone.midpoint, levels, atr)
        # Extra boost if the gap itself aligns with a key level (within 0.5 ATR)
        gap_bottom = zone.start_price if zone.direction == "BULLISH" else zone.end_price
        gap_top = zone.end_price if zone.direction == "BULLISH" else zone.start_price
        for key in ("pdh", "pdl", "pdc", "onh", "onl"):
            lvl = levels.get(key)
            if lvl is not None and atr > 0:
                if abs(lvl - gap_bottom) <= 0.5 * atr or abs(lvl - gap_top) <= 0.5 * atr:
                    confluence = min(1.0, confluence + 0.15)
                    break

        # Volume confirmation: volume on trigger bar vs average
        vol_ratio = bar_volume / avg_volume if avg_volume > 0 else 1.0
        # Displacement candle (candle2) ideally > 1.5x avg — proxy using current vol
        volume = min(1.0, vol_ratio / 1.5)

        # Context alignment: base 0.5, boosted by session
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        ctx = min(1.0, ctx)

        # EMA slope alignment boost
        ema_slope = context.get("ema_slope", "")
        if zone.direction == "BULLISH" and ema_slope in ("UP", "STRONGLY_UP"):
            ctx = min(1.0, ctx + 0.1)
        elif zone.direction == "BEARISH" and ema_slope in ("DOWN", "STRONGLY_DOWN"):
            ctx = min(1.0, ctx + 0.1)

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

    # ------------------------------------------------------------------
    # Target helpers
    # ------------------------------------------------------------------

    def _find_target_above(
        self,
        bar: pd.Series,
        levels: dict[str, float],
        atr: float,
        entry: float,
        risk: float,
    ) -> float:
        """Find the nearest key level above entry as a profit target.

        Falls back to entry + min_rr * risk if no level is found.

        Args:
            bar: Current bar (unused directly, kept for API parity).
            levels: Key levels dict.
            atr: Current ATR value.
            entry: Entry price.
            risk: Dollar risk per point (entry - stop).

        Returns:
            Target price above entry.
        """
        candidates: list[float] = []
        for key in ("pdh", "onh", "or_high"):
            val = levels.get(key)
            if val is not None and val > entry + 0.5 * atr:
                candidates.append(float(val))
        if candidates:
            nearest = min(candidates)
            # Only use key level target if it satisfies min R:R
            if (nearest - entry) / risk >= self.min_rr:
                return nearest
        return entry + risk * self.min_rr

    def _find_target_below(
        self,
        bar: pd.Series,
        levels: dict[str, float],
        atr: float,
        entry: float,
        risk: float,
    ) -> float:
        """Find the nearest key level below entry as a profit target.

        Falls back to entry - min_rr * risk if no level is found.

        Args:
            bar: Current bar (unused directly, kept for API parity).
            levels: Key levels dict.
            atr: Current ATR value.
            entry: Entry price.
            risk: Dollar risk per point (stop - entry).

        Returns:
            Target price below entry.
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
    # Score helpers
    # ------------------------------------------------------------------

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
        """Initialize the SQLite database and create the fvg_zones table.

        Args:
            db_path: Filesystem path to the SQLite database file.
        """
        try:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS fvg_zones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT DEFAULT '5m',
                    direction TEXT NOT NULL,
                    top_price REAL NOT NULL,
                    bottom_price REAL NOT NULL,
                    creation_time TEXT NOT NULL,
                    creation_bar INTEGER NOT NULL,
                    status TEXT DEFAULT 'ACTIVE',
                    mitigated_time TEXT,
                    volume_ratio REAL
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fvg_symbol_bar "
                "ON fvg_zones (symbol, creation_bar)"
            )
            self._conn.commit()
            logger.debug("FVG zone DB initialised at %s", db_path)
        except sqlite3.Error:
            logger.exception("Failed to initialise FVG zone DB at %s", db_path)
            self._conn = None

    def _store_zones(
        self,
        zones: list[FVGZone],
        symbol: str,
        data: pd.DataFrame,
    ) -> None:
        """Persist newly detected FVG zones to the database.

        Skips zones that already exist (identified by symbol + creation_bar).

        Args:
            zones: List of FVGZone objects from detect_fvgs().
            symbol: Instrument symbol (e.g. 'ES').
            data: The source OHLCV DataFrame (used for volume lookup).
        """
        if self._conn is None:
            return

        # Fetch existing (symbol, creation_bar) pairs to avoid duplicates
        try:
            existing = set(
                self._conn.execute(
                    "SELECT creation_bar FROM fvg_zones WHERE symbol = ?", (symbol,)
                ).fetchall()
            )
        except sqlite3.Error:
            logger.exception("Failed to query existing FVG zones")
            return

        rows: list[tuple] = []
        for zone in zones:
            if (zone.bar_index,) in existing:
                continue

            # Determine top/bottom by direction
            if zone.direction == "BULLISH":
                top_price = zone.end_price    # candle3_low = upper boundary
                bottom_price = zone.start_price  # candle1_high = lower boundary
            else:
                top_price = zone.start_price  # candle1_low = upper boundary
                bottom_price = zone.end_price  # candle3_high = lower boundary

            # Volume ratio: candle2 volume vs 20-bar rolling average
            vol_ratio: float | None = None
            candle2_idx = zone.bar_index - 1
            if 0 <= candle2_idx < len(data) and "volume" in data.columns:
                c2_vol = float(data["volume"].iloc[candle2_idx])
                lookback_start = max(0, candle2_idx - 20)
                avg = data["volume"].iloc[lookback_start:candle2_idx].mean()
                if avg > 0:
                    vol_ratio = round(c2_vol / avg, 3)

            status = "FILLED" if zone.filled else ("EXPIRED" if zone.expired else "ACTIVE")

            rows.append((
                symbol,
                zone.timeframe,
                zone.direction,
                top_price,
                bottom_price,
                str(zone.timestamp),
                zone.bar_index,
                status,
                None,        # mitigated_time
                vol_ratio,
            ))

        if not rows:
            return

        try:
            self._conn.executemany(
                """
                INSERT INTO fvg_zones
                    (symbol, timeframe, direction, top_price, bottom_price,
                     creation_time, creation_bar, status, mitigated_time, volume_ratio)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()
            logger.debug("Stored %d new FVG zone(s) for %s", len(rows), symbol)
        except sqlite3.Error:
            logger.exception("Failed to store FVG zones for %s", symbol)

    def close(self) -> None:
        """Close the SQLite connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
