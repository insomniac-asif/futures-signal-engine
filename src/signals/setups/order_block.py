"""Order Block Mitigation setup — entry when price returns to an institutional order block zone.

STATUS: CALIBRATING (2026-03-19)
No backtest data yet. Pending first run to populate tier_lookup.

ICT concept: An order block is the last opposing candle before a significant
displacement (impulsive move). Institutions left unfilled orders in that candle's
price range. When price returns (mitigates) to that zone, those orders become
active again — providing a high-probability entry with a defined stop.

Detection logic:
1. The DataFrame may contain pre-computed ``order_block_bull`` and
   ``order_block_bear`` boolean columns from an upstream indicator. When present,
   they flag the last bearish candle before a bullish displacement (bull OB) and
   the last bullish candle before a bearish displacement (bear OB).
2. If those columns are absent, the setup derives order blocks locally:
   - Bullish OB: scan for the last bearish candle (close < open) immediately
     before a gap-up displacement of >= displacement_atr * ATR.
   - Bearish OB: scan for the last bullish candle (close > open) immediately
     before a gap-down displacement of >= displacement_atr * ATR.
3. Only unmitigated blocks are considered (price has not yet entered the zone).
4. LONG entry: current bar's low enters the bullish OB zone (low <= ob_high)
   AND close stays above ob_low (zone not fully breached).
5. SHORT entry: current bar's high enters the bearish OB zone (high >= ob_low)
   AND close stays below ob_high.
6. Stop:
   - LONG:  ob_low - stop_buffer_atr * ATR
   - SHORT: ob_high + stop_buffer_atr * ATR
7. Target: high of the displacement move (LONG) or low of displacement move
   (SHORT), falling back to entry ± min_rr * risk.

SQLite table: ob_zones tracks every detected order block, its boundaries,
displacement extremes, creation time, and mitigation status.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "signals.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ob_zones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    ob_high REAL NOT NULL,
    ob_low REAL NOT NULL,
    displacement_high REAL,
    displacement_low REAL,
    creation_time TEXT NOT NULL,
    creation_bar INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE'
);
CREATE INDEX IF NOT EXISTS idx_ob_symbol_bar ON ob_zones (symbol, creation_bar);
"""


@dataclass
class _OBZone:
    """Internal representation of an order block zone."""

    direction: str          # "BULLISH" or "BEARISH"
    ob_high: float
    ob_low: float
    displacement_high: float
    displacement_low: float
    bar_index: int          # iloc of the OB candle in the source DataFrame
    mitigated: bool = False


class OrderBlockSetup(Setup):
    """Order Block Mitigation entry detector with SQLite zone persistence.

    Enters when price returns into an active order block zone that has not yet
    been fully mitigated. Stop is placed beyond the OB boundary with an ATR
    buffer. Target is the displacement extreme or a minimum R:R fallback.

    Attributes:
        displacement_atr: Minimum displacement size (in ATR units) required to
            qualify the move as an OB-creating displacement.
        stop_buffer_atr: ATR multiplier added to the stop beyond the OB boundary.
        min_rr: Minimum risk:reward ratio required to emit a signal.
        max_ob_age_bars: Maximum bars since OB creation before it is expired.
        db_path: Optional filesystem path to SQLite database.
    """

    def __init__(
        self,
        displacement_atr: float = 1.0,
        stop_buffer_atr: float = 0.3,
        min_rr: float = 1.5,
        max_ob_age_bars: int = 80,
        db_path: str | None = None,
    ) -> None:
        """Initialize the OrderBlockSetup.

        Args:
            displacement_atr: Minimum size of the displacement move (in ATR
                multiples) required to create a valid order block.
            stop_buffer_atr: Extra ATR buffer beyond the OB boundary for stop
                placement.
            min_rr: Minimum acceptable risk:reward ratio.
            max_ob_age_bars: OB zones older than this many bars are ignored.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to project root.
        """
        self.displacement_atr = displacement_atr
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_ob_age_bars = max_ob_age_bars

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

        # Track which OB zones have already triggered a signal this session
        self._triggered_zones: set[tuple[float, float, str]] = set()

    @property
    def name(self) -> SetupType:
        """Return the setup type identifier."""
        return SetupType.ORDER_BLOCK

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for order block mitigation entries.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Required columns:
                ``open``, ``high``, ``low``, ``close``, ``volume``, ``atr``.
                Optional pre-computed columns: ``order_block_bull``,
                ``order_block_bear``.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, etc.).
            context: Must contain ``instrument``. Optional: ``session``,
                ``regime``, ``mtf_confluence``.

        Returns:
            List of at most one Signal. Empty if no qualifying OB mitigation
            detected.
        """
        instrument = context.get("instrument", "ES")

        required = {"open", "high", "low", "close", "volume", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < 10:
            return []

        atr_current = float(data["atr"].iloc[-1])
        if atr_current <= 0:
            return []

        # Find active order blocks
        zones = self._find_order_blocks(data, atr_current)
        if not zones:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        for zone in zones:
            if signals:
                break

            zone_key = (zone.ob_high, zone.ob_low, zone.direction)
            if zone_key in self._triggered_zones:
                continue

            # Only scan bars after the OB was created
            scan_start = zone.bar_index + 1
            if scan_start >= len(data):
                continue

            for j in range(scan_start, len(data)):
                if signals:
                    break

                bar = data.iloc[j]
                ts = data.index[j]
                atr_val = float(bar.get("atr", atr_current))
                if atr_val <= 0:
                    atr_val = atr_current

                avg_vol = float(rolling_avg_vol.iloc[j])
                if pd.isna(avg_vol) or avg_vol <= 0:
                    avg_vol = float(bar["volume"])

                if zone.direction == "BULLISH":
                    sig = self._check_bull_mitigation(
                        bar=bar,
                        ts=ts,
                        zone=zone,
                        atr_val=atr_val,
                        avg_vol=avg_vol,
                        instrument=instrument,
                        levels=levels,
                        context=context,
                    )
                else:
                    sig = self._check_bear_mitigation(
                        bar=bar,
                        ts=ts,
                        zone=zone,
                        atr_val=atr_val,
                        avg_vol=avg_vol,
                        instrument=instrument,
                        levels=levels,
                        context=context,
                    )

                if sig is not None:
                    signals.append(sig)
                    self._triggered_zones.add(zone_key)
                    self._log_zone(
                        symbol=instrument,
                        zone=zone,
                        creation_time=str(data.index[zone.bar_index]),
                        status="MITIGATED",
                    )

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup.

        Returns:
            Dict of tunable parameters used by the backtester.
        """
        return {
            "displacement_atr": self.displacement_atr,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "max_ob_age_bars": self.max_ob_age_bars,
        }

    # ------------------------------------------------------------------
    # Order block detection
    # ------------------------------------------------------------------

    def _find_order_blocks(
        self,
        data: pd.DataFrame,
        atr_current: float,
    ) -> list[_OBZone]:
        """Detect active order block zones in the lookback window.

        Uses pre-computed ``order_block_bull`` / ``order_block_bear`` columns
        when available. Falls back to local derivation otherwise.

        Args:
            data: Full OHLCV DataFrame.
            atr_current: Current ATR value for displacement threshold.

        Returns:
            List of active (non-mitigated) _OBZone objects, most recent first.
        """
        # CORRECTED 2026-07-06 (reports/wf_ob_validate_2026-07-06.md): ALWAYS
        # derive zones locally. The pre-computed ob_in_bullish_zone /
        # ob_in_bearish_zone columns (src/indicators/order_blocks.py) are set on
        # the RETEST/mitigation bar, not the OB-creation candle, so the old
        # column path (_zones_from_columns) read the wrong bar's open/close as the
        # zone boundaries — a structurally broken, losing signal (live ES OB: 23%
        # WR / PF 0.55). Local derivation anchors on the true OB candle and is the
        # walk-forward-validated path (ES/NQ/GC PF ~2). _zones_from_columns is
        # retained below (unused) for reference.
        return self._derive_zones_locally(data, atr_current)

    def _zones_from_columns(
        self,
        data: pd.DataFrame,
        atr_current: float,
    ) -> list[_OBZone]:
        """Extract order blocks from pre-computed indicator columns.

        Args:
            data: OHLCV DataFrame with ``order_block_bull`` and/or
                ``order_block_bear`` boolean columns.
            atr_current: Current ATR value.

        Returns:
            List of _OBZone objects.
        """
        zones: list[_OBZone] = []
        lookback_start = max(0, len(data) - self.max_ob_age_bars)

        if "ob_in_bullish_zone" in data.columns:
            bull_mask = data["ob_in_bullish_zone"].iloc[lookback_start:].astype(bool)
            for rel_idx in bull_mask[bull_mask].index:
                iloc = data.index.get_loc(rel_idx)
                bar = data.iloc[iloc]
                # Bullish OB: the bearish candle range before displacement
                ob_high = float(bar["open"])   # open of bearish candle = OB top
                ob_low = float(bar["close"])   # close of bearish candle = OB bottom
                if ob_high <= ob_low:
                    ob_high, ob_low = float(bar["high"]), float(bar["low"])

                # Displacement high = max of subsequent bars (simple: next 5 bars)
                disp_end = min(len(data), iloc + 6)
                disp_slice = data.iloc[iloc + 1: disp_end]
                disp_high = float(disp_slice["high"].max()) if not disp_slice.empty else ob_high
                disp_low = float(disp_slice["low"].min()) if not disp_slice.empty else ob_low

                # Check not yet mitigated (current price hasn't entered zone from below)
                current_low = float(data["low"].iloc[-1])
                if current_low <= ob_low:
                    continue  # Fully mitigated

                zones.append(_OBZone(
                    direction="BULLISH",
                    ob_high=ob_high,
                    ob_low=ob_low,
                    displacement_high=disp_high,
                    displacement_low=disp_low,
                    bar_index=iloc,
                ))

        if "ob_in_bearish_zone" in data.columns:
            bear_mask = data["ob_in_bearish_zone"].iloc[lookback_start:].astype(bool)
            for rel_idx in bear_mask[bear_mask].index:
                iloc = data.index.get_loc(rel_idx)
                bar = data.iloc[iloc]
                # Bearish OB: the bullish candle range before displacement
                ob_high = float(bar["close"])   # close of bullish candle = OB top
                ob_low = float(bar["open"])     # open of bullish candle = OB bottom
                if ob_high <= ob_low:
                    ob_high, ob_low = float(bar["high"]), float(bar["low"])

                disp_end = min(len(data), iloc + 6)
                disp_slice = data.iloc[iloc + 1: disp_end]
                disp_high = float(disp_slice["high"].max()) if not disp_slice.empty else ob_high
                disp_low = float(disp_slice["low"].min()) if not disp_slice.empty else ob_low

                current_high = float(data["high"].iloc[-1])
                if current_high >= ob_high:
                    continue  # Fully mitigated

                zones.append(_OBZone(
                    direction="BEARISH",
                    ob_high=ob_high,
                    ob_low=ob_low,
                    displacement_high=disp_high,
                    displacement_low=disp_low,
                    bar_index=iloc,
                ))

        # Most recent first
        zones.sort(key=lambda z: z.bar_index, reverse=True)
        return zones

    def _derive_zones_locally(
        self,
        data: pd.DataFrame,
        atr_current: float,
    ) -> list[_OBZone]:
        """Derive order block zones from raw OHLCV data.

        Scans the lookback window for the last opposing candle before a
        displacement that exceeds displacement_atr * ATR.

        Args:
            data: OHLCV DataFrame.
            atr_current: Current ATR value for displacement threshold.

        Returns:
            List of _OBZone objects, most recent first.
        """
        lookback_start = max(0, len(data) - self.max_ob_age_bars)
        lookback = data.iloc[lookback_start:]
        min_displacement = self.displacement_atr * atr_current

        opens = lookback["open"].values
        closes = lookback["close"].values
        highs = lookback["high"].values
        lows = lookback["low"].values

        zones: list[_OBZone] = []

        for i in range(1, len(lookback) - 2):
            # Check for bullish displacement starting at bar i+1
            displacement_up = highs[i + 1] - closes[i]
            if displacement_up >= min_displacement and closes[i] < opens[i]:
                # Bearish candle at i, followed by bullish displacement
                ob_high = float(opens[i])
                ob_low = float(closes[i])
                if ob_high <= ob_low:
                    ob_high = float(highs[i])
                    ob_low = float(lows[i])

                # Displacement extreme = max high in next 5 bars
                disp_end = min(len(lookback), i + 6)
                disp_high = float(highs[i + 1: disp_end].max())
                disp_low = float(lows[i + 1: disp_end].min())

                # Current bar low must be above ob_low (zone not yet mitigated)
                current_low = float(lookback["low"].iloc[-1])
                if current_low > ob_low:
                    abs_iloc = lookback_start + i
                    zones.append(_OBZone(
                        direction="BULLISH",
                        ob_high=ob_high,
                        ob_low=ob_low,
                        displacement_high=disp_high,
                        displacement_low=disp_low,
                        bar_index=abs_iloc,
                    ))

            # Check for bearish displacement starting at bar i+1
            displacement_dn = closes[i] - lows[i + 1]
            if displacement_dn >= min_displacement and closes[i] > opens[i]:
                # Bullish candle at i, followed by bearish displacement
                ob_high = float(closes[i])
                ob_low = float(opens[i])
                if ob_high <= ob_low:
                    ob_high = float(highs[i])
                    ob_low = float(lows[i])

                disp_end = min(len(lookback), i + 6)
                disp_high = float(highs[i + 1: disp_end].max())
                disp_low = float(lows[i + 1: disp_end].min())

                current_high = float(lookback["high"].iloc[-1])
                if current_high < ob_high:
                    abs_iloc = lookback_start + i
                    zones.append(_OBZone(
                        direction="BEARISH",
                        ob_high=ob_high,
                        ob_low=ob_low,
                        displacement_high=disp_high,
                        displacement_low=disp_low,
                        bar_index=abs_iloc,
                    ))

        zones.sort(key=lambda z: z.bar_index, reverse=True)
        return zones

    # ------------------------------------------------------------------
    # Mitigation checkers
    # ------------------------------------------------------------------

    def _check_bull_mitigation(
        self,
        bar: pd.Series,
        ts: Any,
        zone: _OBZone,
        atr_val: float,
        avg_vol: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Check if this bar is a bullish OB mitigation entry.

        Entry condition: bar low enters the OB zone (low <= ob_high) AND
        bar close stays above ob_low (zone not fully breached — partial fill).

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of current bar.
            zone: The bullish order block zone.
            atr_val: Current ATR value.
            avg_vol: Rolling 20-bar average volume.
            instrument: Contract symbol string.
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Signal if conditions met, else None.
        """
        low_enters_zone = float(bar["low"]) <= zone.ob_high
        close_above_ob_low = float(bar["close"]) >= zone.ob_low
        if not (low_enters_zone and close_above_ob_low):
            return None

        entry = float(bar["close"])
        stop = zone.ob_low - self.stop_buffer_atr * atr_val
        risk = entry - stop
        if risk <= 0:
            return None

        target = self._find_target_above(entry, zone, levels, atr_val, risk)
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        bar_vol = float(bar["volume"])
        scores = self._score(
            zone=zone,
            atr_val=atr_val,
            rr=rr,
            bar_volume=bar_vol,
            avg_volume=avg_vol,
            levels=levels,
            context=context,
        )

        notes = (
            f"ORDER BLOCK LONG mitigation — bullish OB zone {zone.ob_low:.2f}–{zone.ob_high:.2f}. "
            f"Bar low {bar['low']:.2f} entered zone; close {entry:.2f} above ob_low. "
            f"Stop {stop:.2f} (below OB low {zone.ob_low:.2f} - {self.stop_buffer_atr}xATR). "
            f"Target {target:.2f} (displacement high {zone.displacement_high:.2f}). "
            f"R:R {rr:.1f}. Regime: {context.get('regime', 'N/A')}"
        )

        sig = Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.ORDER_BLOCK,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )
        sig.compute_tp_levels()
        return sig

    def _check_bear_mitigation(
        self,
        bar: pd.Series,
        ts: Any,
        zone: _OBZone,
        atr_val: float,
        avg_vol: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Check if this bar is a bearish OB mitigation entry.

        Entry condition: bar high enters the OB zone (high >= ob_low) AND
        bar close stays below ob_high (zone not fully breached).

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of current bar.
            zone: The bearish order block zone.
            atr_val: Current ATR value.
            avg_vol: Rolling 20-bar average volume.
            instrument: Contract symbol string.
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Signal if conditions met, else None.
        """
        high_enters_zone = float(bar["high"]) >= zone.ob_low
        close_below_ob_high = float(bar["close"]) <= zone.ob_high
        if not (high_enters_zone and close_below_ob_high):
            return None

        entry = float(bar["close"])
        stop = zone.ob_high + self.stop_buffer_atr * atr_val
        risk = stop - entry
        if risk <= 0:
            return None

        target = self._find_target_below(entry, zone, levels, atr_val, risk)
        rr = (entry - target) / risk
        if rr < self.min_rr:
            return None

        bar_vol = float(bar["volume"])
        scores = self._score(
            zone=zone,
            atr_val=atr_val,
            rr=rr,
            bar_volume=bar_vol,
            avg_volume=avg_vol,
            levels=levels,
            context=context,
        )

        notes = (
            f"ORDER BLOCK SHORT mitigation — bearish OB zone {zone.ob_low:.2f}–{zone.ob_high:.2f}. "
            f"Bar high {bar['high']:.2f} entered zone; close {entry:.2f} below ob_high. "
            f"Stop {stop:.2f} (above OB high {zone.ob_high:.2f} + {self.stop_buffer_atr}xATR). "
            f"Target {target:.2f} (displacement low {zone.displacement_low:.2f}). "
            f"R:R {rr:.1f}. Regime: {context.get('regime', 'N/A')}"
        )

        sig = Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.ORDER_BLOCK,
            direction=Direction.SHORT,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )
        sig.compute_tp_levels()
        return sig

    # ------------------------------------------------------------------
    # Target helpers
    # ------------------------------------------------------------------

    def _find_target_above(
        self,
        entry: float,
        zone: _OBZone,
        levels: dict[str, float],
        atr: float,
        risk: float,
    ) -> float:
        """Find the profit target above entry for a long OB trade.

        Prefers the displacement high, then key levels, then min_rr fallback.

        Args:
            entry: Entry price.
            zone: The order block zone (for displacement_high).
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (entry - stop).

        Returns:
            Target price.
        """
        candidates: list[float] = []

        # Primary target: displacement high
        if zone.displacement_high > entry + 0.5 * atr:
            candidates.append(zone.displacement_high)

        # Key levels above entry
        for key in ("pdh", "onh", "or_high"):
            val = levels.get(key)
            if val is not None and float(val) > entry + 0.5 * atr:
                candidates.append(float(val))

        if candidates:
            nearest = min(candidates)
            if (nearest - entry) / risk >= self.min_rr:
                return nearest
        return entry + risk * self.min_rr

    def _find_target_below(
        self,
        entry: float,
        zone: _OBZone,
        levels: dict[str, float],
        atr: float,
        risk: float,
    ) -> float:
        """Find the profit target below entry for a short OB trade.

        Prefers the displacement low, then key levels, then min_rr fallback.

        Args:
            entry: Entry price.
            zone: The order block zone (for displacement_low).
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (stop - entry).

        Returns:
            Target price.
        """
        candidates: list[float] = []

        if zone.displacement_low > 0 and zone.displacement_low < entry - 0.5 * atr:
            candidates.append(zone.displacement_low)

        for key in ("pdl", "onl", "or_low"):
            val = levels.get(key)
            if val is not None and float(val) < entry - 0.5 * atr:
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
        zone: _OBZone,
        atr_val: float,
        rr: float,
        bar_volume: float,
        avg_volume: float,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Compute the six-dimension score breakdown for an OB signal.

        Args:
            zone: The order block zone being traded.
            atr_val: Current ATR value.
            rr: Risk:reward ratio.
            bar_volume: Volume on the mitigation bar.
            avg_volume: Rolling 20-bar average volume.
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Dict with keys: pattern_quality, level_confluence,
            volume_confirmation, context_alignment, risk_reward,
            mtf_confluence. All values in [0.0, 1.0].
        """
        # Pattern quality: OB zone size relative to ATR
        ob_size = zone.ob_high - zone.ob_low
        size_ratio = ob_size / atr_val if atr_val > 0 else 0.5
        # Small tight OBs (0.2–0.5 ATR) are cleaner; very wide ones are noisier
        if 0.2 <= size_ratio <= 0.5:
            pattern = 0.85
        elif size_ratio < 0.2:
            pattern = 0.6    # Possibly noise
        else:
            pattern = max(0.5, 0.85 - (size_ratio - 0.5) * 0.3)
        pattern = min(1.0, pattern)

        # Level confluence: check OB midpoint against key levels
        midpoint = (zone.ob_high + zone.ob_low) / 2.0
        confluence = self._level_confluence(midpoint, levels, atr_val)

        # Volume confirmation: mitigation bar should be low-volume (no distribution)
        vol_ratio = bar_volume / avg_volume if avg_volume > 0 else 1.0
        if vol_ratio < 0.8:
            volume = min(1.0, 0.7 + (0.8 - vol_ratio) * 0.3)   # Low vol = healthy retest
        elif vol_ratio <= 1.2:
            volume = 0.6
        else:
            volume = max(0.2, 0.6 - (vol_ratio - 1.2) * 0.2)   # High vol = possible failure

        # Context alignment
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        elif session in ("LONDON", "LONDON_US_OVERLAP"):
            ctx += 0.1
        regime = context.get("regime", "")
        if zone.direction == "BULLISH" and regime == "TRENDING":
            ctx += 0.1
        elif zone.direction == "BEARISH" and regime == "RANGING":
            ctx += 0.05
        ctx = min(1.0, ctx)

        rr_score = min(1.0, rr / 3.0)

        # MTF confluence
        mtf = {"STRONG": 1.0, "MODERATE": 0.7, "WEAK": 0.4, "CONFLICTING": 0.1}.get(
            context.get("mtf_confluence", "WEAK"), 0.4
        )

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
        """Score how many key levels are near a given price.

        Args:
            price: Price to check (OB zone midpoint).
            levels: Key levels dict.
            atr: ATR value for proximity threshold.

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

    # ------------------------------------------------------------------
    # SQLite persistence
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Initialize SQLite database and create ob_zones table."""
        try:
            conn = sqlite3.connect(str(self._db_path), timeout=5)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            conn.commit()
            conn.close()
        except Exception:
            logger.debug("OrderBlock: failed to init DB", exc_info=True)

    def _log_zone(
        self,
        symbol: str,
        zone: _OBZone,
        creation_time: str,
        status: str = "ACTIVE",
    ) -> None:
        """Persist an order block zone event to SQLite.

        Args:
            symbol: Instrument symbol.
            zone: The _OBZone being logged.
            creation_time: ISO timestamp string of the OB candle.
            status: Zone status string (ACTIVE / MITIGATED / EXPIRED).
        """
        try:
            conn = sqlite3.connect(str(self._db_path), timeout=5)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                INSERT INTO ob_zones
                    (symbol, direction, ob_high, ob_low, displacement_high,
                     displacement_low, creation_time, creation_bar, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    zone.direction,
                    zone.ob_high,
                    zone.ob_low,
                    zone.displacement_high,
                    zone.displacement_low,
                    creation_time,
                    zone.bar_index,
                    status,
                ),
            )
            conn.commit()
            conn.close()
        except Exception:
            logger.debug("OrderBlock: failed to log OB zone", exc_info=True)
