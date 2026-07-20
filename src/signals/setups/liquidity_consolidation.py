"""Liquidity Consolidation Setup — ICT-style consolidation zone with two signal models.

STATUS: DISABLED (2026-03-18)
Reason: PF < 1.0 on all instruments in initial 50-day backtest (ES 0.68, NQ 0.50, GC 0.46).
The fallback consolidation detection triggers on noisy ranges. Needs tighter
session-time filters and a volume confirmation requirement before re-enabling.
Re-evaluate when ≥100 trades are available per instrument.
Code is preserved and included in future backtests via backtest_ict.py.

Model A (Real Breakout):
    Price cleanly closes outside a confirmed consolidation range with volume.
    Entry on breakout bar close; stop on opposite side of range (or midpoint if
    range > 2*ATR); target is measured move (range height projected).

Model B (Fake Breakout / Liquidity Sweep):
    Price sweeps above/below the range boundary and closes back inside —
    institutional liquidity hunt. Entry is the close of the sweep bar;
    stop is beyond the wick; target is the opposite side of the range.

Model B is checked first (higher probability when aligned with a key level).

Equal-highs/lows detection within the consolidation window estimates stop
clusters at the range boundaries, boosting conviction when more liquidity is
resting there.

All detected zones are persisted to SQLite via the ICTZonesDB helper.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today

logger = logging.getLogger(__name__)

# Tick approximation used when instrument tick_size is unavailable from context.
_DEFAULT_TICK = 0.25

# How far (in price) two swing highs/lows must be to count as "equal" levels.
_EQUAL_LEVEL_TICKS = 2


class LiquidityConsolidationSetup(Setup):
    """ICT liquidity consolidation detector.

    Detects two complementary signal models from the same consolidation zone:

    - Model A: A genuine directional breakout with volume confirmation and a
      clean close outside the range.
    - Model B: A liquidity sweep (fake breakout) — price hunts stops beyond the
      range then closes back inside, signalling a reversal toward the opposite
      boundary.

    Args:
        min_consol_bars: Minimum number of bars the consolidation must span
            before a signal is valid. Default 15.
        stop_buffer_atr: ATR multiplier added beyond the sweep wick for Model B
            stops. Default 0.2.
        min_rr: Minimum acceptable risk-to-reward ratio. Signals below this
            threshold are discarded. Default 1.0.
        db_path: Path to the ICT zones SQLite database. Pass ``None`` to skip
            persistence (useful for backtesting).
    """

    def __init__(
        self,
        min_consol_bars: int = 15,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.0,
        scan_window: int = 50,
        db_path: str | None = "data/ict_zones.db",
    ) -> None:
        self.min_consol_bars = min_consol_bars
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.scan_window = scan_window
        self._db_path = db_path
        self._db: Any | None = None  # lazy-loaded ICTZonesDB instance

        if db_path is not None:
            self._db = self._load_db(db_path)

    # ------------------------------------------------------------------
    # Setup protocol
    # ------------------------------------------------------------------

    @property
    def name(self) -> SetupType:
        """Return the setup type identifier."""
        return SetupType.LIQUIDITY_CONSOLIDATION

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for liquidity consolidation signals.

        Checks the most-recent bar only (index -1). Returns at most one Signal.

        Args:
            data: OHLCV DataFrame with pre-computed indicator columns.
                Required: ``is_consolidating``, ``consolidation_high``,
                ``consolidation_low``, ``consolidation_bars``, ``atr``.
                Optional (enable equal-level scoring): ``swing_high``,
                ``swing_low``.
                Sweep detection also uses: ``is_squeeze``,
                ``consolidation_breakout``, ``breakout_direction``.
            levels: Today's key levels (pdh, pdl, pdc, onh, onl, …).
            context: Contextual metadata (session, regime, mtf_confluence, …).

        Returns:
            A list containing zero or one Signal.
        """
        instrument = context.get("instrument", "ES")

        required = {
            "is_consolidating",
            "consolidation_high",
            "consolidation_low",
            "consolidation_bars",
            "atr",
        }
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < 2:
            return []

        # We look at the *previous* bar for consolidation state and the
        # *current* bar for the breakout / sweep event.
        prev = data.iloc[-2]
        curr = data.iloc[-1]
        ts = data.index[-1]

        # Rolling 20-bar average volume (needed for Model B sweep check).
        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()

        # Use a fallback min_consol_bars of 10 for the rolling scan path.
        eff_min_bars = self.min_consol_bars
        max_range_atr_mult = 3.0  # consolidation range <= 3.0 * ATR

        # ── Rolling scan: check recent bars as potential breakout/sweep ──
        scan_start = max(eff_min_bars, len(data) - self.scan_window)
        scan_start = clamp_scan_start_to_today(data, scan_start)
        for bar_idx in range(scan_start, len(data)):
            scan_bar = data.iloc[bar_idx]
            scan_ts = data.index[bar_idx]
            atr_val = float(scan_bar.get("atr", 0))
            if atr_val <= 0:
                continue

            # Try indicator-computed consolidation on the previous bar.
            prev_bar = data.iloc[bar_idx - 1]
            use_indicator = bool(prev_bar.get("is_consolidating", False))
            is_squeeze = bool(prev_bar.get("is_squeeze", False))

            if use_indicator:
                ch = float(prev_bar.get("consolidation_high", np.nan))
                cl = float(prev_bar.get("consolidation_low", np.nan))
                consol_bars = int(prev_bar.get("consolidation_bars", 0))
                if np.isnan(ch) or np.isnan(cl) or consol_bars < eff_min_bars:
                    continue
            else:
                # Fallback: rolling window of eff_min_bars preceding this bar.
                win_start = bar_idx - eff_min_bars
                ch = float(np.max(data["high"].values[win_start:bar_idx]))
                cl = float(np.min(data["low"].values[win_start:bar_idx]))
                consol_bars = eff_min_bars
                if ch - cl > max_range_atr_mult * atr_val:
                    continue  # Range too wide, not a consolidation

            if np.isnan(ch) or np.isnan(cl) or ch <= cl:
                continue

            consol_range = ch - cl
            avg_vol = float(rolling_avg_vol.iloc[bar_idx])
            if np.isnan(avg_vol) or avg_vol <= 0:
                avg_vol = float(scan_bar["volume"])

            eq_highs, eq_lows = self._count_equal_levels(
                data, ch, cl, consol_bars, atr_val
            )

            # Model B first (higher priority)
            signal = self._check_model_b(
                scan_bar, scan_ts, ch, cl, consol_range, atr_val, avg_vol,
                is_squeeze, consol_bars, eq_highs, eq_lows,
                instrument, levels, context,
            )
            if signal is not None:
                self._persist_zone(
                    instrument, ch, cl, consol_bars, eq_highs, eq_lows,
                    "SHORT" if signal.direction == Direction.SHORT else "LONG",
                    "FAKE_BREAKOUT", scan_ts,
                )
                return [signal]

            # Model A (real breakout)
            signal = self._check_model_a(
                scan_bar, scan_ts, ch, cl, consol_range, atr_val, avg_vol,
                is_squeeze, consol_bars, eq_highs, eq_lows,
                instrument, levels, context,
            )
            if signal is not None:
                self._persist_zone(
                    instrument, ch, cl, consol_bars, eq_highs, eq_lows,
                    "LONG" if signal.direction == Direction.LONG else "SHORT",
                    "REAL_BREAKOUT", scan_ts,
                )
                return [signal]

        return []

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup.

        Returns:
            Dictionary of parameter names to their current values.
        """
        return {
            "min_consol_bars": self.min_consol_bars,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
        }

    # ------------------------------------------------------------------
    # Inline consolidation detection (fallback when indicator is silent)
    # ------------------------------------------------------------------

    def _detect_inline_consolidation(
        self,
        data: pd.DataFrame,
        atr_val: float,
        max_range_atr: float = 3.0,
        lookback: int = 60,
    ) -> tuple[float, float, int]:
        """Detect consolidation by scanning backwards for a range-bound period.

        Uses range size alone (no volume contraction) as the consolidation filter.
        Finds the longest recent window where (highest_high - lowest_low) <= max_range_atr * ATR.

        Args:
            data: OHLCV DataFrame.
            atr_val: Current ATR value.
            max_range_atr: Max range as multiple of ATR to qualify as consolidation.
            lookback: How many bars back to search.

        Returns:
            Tuple of (range_high, range_low, bar_count). Returns (nan, nan, 0) if
            no consolidation period is found that meets min_consol_bars.
        """
        highs = data["high"].values
        lows = data["low"].values
        n = len(data)
        # Use the penultimate bar as the "previous" bar check point
        end_idx = n - 2  # index of prev bar

        max_allowed_range = max_range_atr * atr_val
        best_bars = 0
        best_ch = np.nan
        best_cl = np.nan

        for start in range(max(0, end_idx - lookback), end_idx - self.min_consol_bars + 1):
            window_high = np.max(highs[start:end_idx + 1])
            window_low = np.min(lows[start:end_idx + 1])
            if (window_high - window_low) <= max_allowed_range:
                bars = end_idx - start + 1
                if bars > best_bars:
                    best_bars = bars
                    best_ch = window_high
                    best_cl = window_low

        return best_ch, best_cl, best_bars

    # ------------------------------------------------------------------
    # Model A — real breakout
    # ------------------------------------------------------------------

    def _check_model_a(
        self,
        curr: pd.Series,
        ts: datetime,
        ch: float,
        cl: float,
        consol_range: float,
        atr_val: float,
        avg_vol: float,
        is_squeeze: bool,
        consol_bars: int,
        eq_highs: int,
        eq_lows: int,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Evaluate Model A — genuine directional breakout.

        Args:
            curr: Current (breakout candidate) bar.
            ts: Timestamp of the current bar.
            ch: Consolidation range high.
            cl: Consolidation range low.
            consol_range: Height of the consolidation range (ch - cl).
            atr_val: Current ATR value.
            avg_vol: 20-bar average volume.
            is_squeeze: Whether a Bollinger-inside-Keltner squeeze was active.
            consol_bars: Number of bars the consolidation lasted.
            eq_highs: Equal-highs count at the top of the range.
            eq_lows: Equal-lows count at the bottom of the range.
            instrument: Contract symbol.
            levels: Key levels dict.
            context: Contextual metadata.

        Returns:
            A Signal if all Model A conditions are met, else None.
        """
        # Use indicator's breakout flag when available, else derive from close position.
        entry = float(curr["close"])
        indicator_bo = bool(curr.get("consolidation_breakout", False))
        indicator_dir = str(curr.get("breakout_direction", ""))

        if indicator_bo and indicator_dir in ("LONG", "SHORT"):
            bo_dir = indicator_dir
        elif entry > ch:
            bo_dir = "LONG"
        elif entry < cl:
            bo_dir = "SHORT"
        else:
            return None

        if bo_dir == "LONG":
            # Close must be cleanly above range high (not just a wick).
            if entry <= ch and not (indicator_bo and indicator_dir == "LONG"):
                return None
            # Stop: opposite side of range, or midpoint for very wide ranges.
            stop = cl if consol_range <= 2 * atr_val else (ch + cl) / 2.0
            risk = entry - stop
            if risk <= 0:
                return None
            target = entry + consol_range  # Measured move
            rr = (target - entry) / risk
            direction = Direction.LONG

        else:  # SHORT
            if entry >= cl and not (indicator_bo and indicator_dir == "SHORT"):
                return None
            stop = ch if consol_range <= 2 * atr_val else (ch + cl) / 2.0
            risk = stop - entry
            if risk <= 0:
                return None
            target = entry - consol_range
            rr = (entry - target) / risk
            direction = Direction.SHORT

        if rr < self.min_rr:
            return None

        scores = self._score(
            pattern_base=self._pattern_quality_a(consol_bars, is_squeeze),
            entry=entry,
            atr_val=atr_val,
            rr=rr,
            bar_volume=float(curr["volume"]),
            avg_volume=avg_vol,
            levels=levels,
            context=context,
            eq_count=eq_highs if bo_dir == "LONG" else eq_lows,
        )

        notes = (
            f"Liquidity consolidation real breakout {bo_dir.lower()} — "
            f"{consol_bars}-bar range ({consol_range:.2f} pts) broken with close at {entry:.2f}. "
            f"{'Bollinger squeeze preceding breakout — volatility expansion. ' if is_squeeze else ''}"
            f"Equal {'highs' if bo_dir == 'LONG' else 'lows'} count: "
            f"{eq_highs if bo_dir == 'LONG' else eq_lows} "
            f"(stop clusters swept). "
            f"Stop {stop:.2f} → Target {target:.2f} (R:R {rr:.1f}). "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.LIQUIDITY_CONSOLIDATION,
            direction=direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Model B — fake breakout / liquidity sweep
    # ------------------------------------------------------------------

    def _check_model_b(
        self,
        curr: pd.Series,
        ts: datetime,
        ch: float,
        cl: float,
        consol_range: float,
        atr_val: float,
        avg_vol: float,
        is_squeeze: bool,
        consol_bars: int,
        eq_highs: int,
        eq_lows: int,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Evaluate Model B — liquidity sweep / fake breakout reversal.

        A bearish sweep occurs when the current bar's high exceeds
        ``consolidation_high`` but the close falls back inside the range —
        institutions swept buy-stop liquidity then dumped price. We short.

        A bullish sweep is the mirror: low breaks ``consolidation_low`` but
        close returns inside — sell-stop liquidity was hunted. We go long.

        Args:
            curr: Current bar being evaluated.
            ts: Timestamp of the current bar.
            ch: Consolidation range high.
            cl: Consolidation range low.
            consol_range: Height of the consolidation range (ch - cl).
            atr_val: Current ATR value.
            avg_vol: 20-bar average volume.
            is_squeeze: Whether a Bollinger-inside-Keltner squeeze was active.
            consol_bars: Number of bars the consolidation lasted.
            eq_highs: Equal-highs count at the top of the range.
            eq_lows: Equal-lows count at the bottom of the range.
            instrument: Contract symbol.
            levels: Key levels dict.
            context: Contextual metadata.

        Returns:
            A Signal if sweep conditions and volume filter pass, else None.
        """
        bar_vol = float(curr["volume"])
        vol_ratio = bar_vol / avg_vol if avg_vol > 0 else 1.0

        # Institutional sweep requires elevated volume.
        if vol_ratio < 1.2:
            return None

        bar_high = float(curr["high"])
        bar_low = float(curr["low"])
        bar_close = float(curr["close"])

        # ── Bearish sweep (swept above, closed back inside) → SHORT ───
        if bar_high > ch and bar_close < ch:
            entry = bar_close
            stop = bar_high + self.stop_buffer_atr * atr_val
            risk = stop - entry
            if risk <= 0:
                return None
            target = cl  # Opposite side of consolidation
            rr = (entry - target) / risk
            if rr < self.min_rr:
                return None

            scores = self._score(
                pattern_base=self._pattern_quality_b(eq_highs, is_squeeze),
                entry=entry,
                atr_val=atr_val,
                rr=rr,
                bar_volume=bar_vol,
                avg_volume=avg_vol,
                levels=levels,
                context=context,
                eq_count=eq_highs,
            )

            return Signal(
                timestamp=ts,
                instrument=instrument,
                setup_type=SetupType.LIQUIDITY_CONSOLIDATION,
                direction=Direction.SHORT,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=(
                    f"Liquidity consolidation bearish sweep — bar swept above range high "
                    f"{ch:.2f} to {bar_high:.2f} then closed back inside at {bar_close:.2f}. "
                    f"Equal highs count at boundary: {eq_highs} (stop cluster liquidated). "
                    f"Volume ratio {vol_ratio:.2f}x (institutional activity). "
                    f"{'Bollinger squeeze prior — compressed energy released. ' if is_squeeze else ''}"
                    f"Stop {stop:.2f} → Target {target:.2f} (range bottom, R:R {rr:.1f}). "
                    f"Regime: {context.get('regime', 'N/A')}"
                ),
            )

        # ── Bullish sweep (swept below, closed back inside) → LONG ────
        if bar_low < cl and bar_close > cl:
            entry = bar_close
            stop = bar_low - self.stop_buffer_atr * atr_val
            risk = entry - stop
            if risk <= 0:
                return None
            target = ch  # Opposite side of consolidation
            rr = (target - entry) / risk
            if rr < self.min_rr:
                return None

            scores = self._score(
                pattern_base=self._pattern_quality_b(eq_lows, is_squeeze),
                entry=entry,
                atr_val=atr_val,
                rr=rr,
                bar_volume=bar_vol,
                avg_volume=avg_vol,
                levels=levels,
                context=context,
                eq_count=eq_lows,
            )

            return Signal(
                timestamp=ts,
                instrument=instrument,
                setup_type=SetupType.LIQUIDITY_CONSOLIDATION,
                direction=Direction.LONG,
                entry_price=entry,
                stop_price=stop,
                target_price=target,
                risk_reward=rr,
                score_breakdown=scores,
                context=context,
                notes=(
                    f"Liquidity consolidation bullish sweep — bar swept below range low "
                    f"{cl:.2f} to {bar_low:.2f} then closed back inside at {bar_close:.2f}. "
                    f"Equal lows count at boundary: {eq_lows} (stop cluster liquidated). "
                    f"Volume ratio {vol_ratio:.2f}x (institutional activity). "
                    f"{'Bollinger squeeze prior — compressed energy released. ' if is_squeeze else ''}"
                    f"Stop {stop:.2f} → Target {target:.2f} (range top, R:R {rr:.1f}). "
                    f"Regime: {context.get('regime', 'N/A')}"
                ),
            )

        return None

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        pattern_base: float,
        entry: float,
        atr_val: float,
        rr: float,
        bar_volume: float,
        avg_volume: float,
        levels: dict[str, float],
        context: dict[str, Any],
        eq_count: int,
    ) -> dict[str, float]:
        """Compute the 6-dimension score breakdown.

        Args:
            pattern_base: Pre-computed pattern quality base score (0-1).
            entry: Entry price (used for level-confluence lookup).
            atr_val: ATR for confluence distance calculation.
            rr: Risk-to-reward ratio.
            bar_volume: Volume of the signal bar.
            avg_volume: 20-bar rolling average volume.
            levels: Key levels dict.
            context: Contextual metadata.
            eq_count: Number of equal highs or lows at the relevant boundary.

        Returns:
            Dictionary with exactly the six required score keys.
        """
        # Pattern quality: base + equal-level bonus (each equal level = +0.05, cap 1.0)
        eq_bonus = min(0.3, eq_count * 0.05)
        pattern = min(1.0, pattern_base + eq_bonus)

        # Level confluence
        confluence = self._level_confluence(entry, levels, atr_val)

        # Volume confirmation
        vol_ratio = bar_volume / avg_volume if avg_volume > 0 else 1.0
        volume = min(1.0, vol_ratio / 2.0)

        # Context alignment: session boost + London/US overlap bonus
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        elif session == "LONDON_US_OVERLAP":
            ctx += 0.1
        # Asia → London transition is highest confidence for this setup.
        if session in ("LONDON", "LONDON_US_OVERLAP"):
            # Could also check if previous session was ASIA via context.
            prior_session = context.get("prior_session", "")
            if prior_session in ("ASIA", "ASIA_OPEN"):
                ctx += 0.1
        ctx = min(1.0, ctx)

        # Risk / reward score (linear, capped at 1.0 for R:R >= 3)
        rr_score = min(1.0, rr / 3.0)

        # Multi-timeframe confluence
        mtf = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }.get(context.get("mtf_confluence", "WEAK"), 0.4)

        return {
            "pattern_quality": round(pattern, 4),
            "level_confluence": round(confluence, 4),
            "volume_confirmation": round(volume, 4),
            "context_alignment": round(ctx, 4),
            "risk_reward": round(rr_score, 4),
            "mtf_confluence": round(mtf, 4),
        }

    # ------------------------------------------------------------------
    # Pattern quality helpers
    # ------------------------------------------------------------------

    def _pattern_quality_a(self, consol_bars: int, is_squeeze: bool) -> float:
        """Base pattern quality for Model A (real breakout).

        Longer consolidation → higher quality. Squeeze adds +0.2.

        Args:
            consol_bars: Number of bars in the consolidation.
            is_squeeze: Whether a Bollinger squeeze was active.

        Returns:
            Pattern quality score in [0, 1].
        """
        duration_score = min(0.8, consol_bars / 30.0)
        return min(1.0, duration_score + (0.2 if is_squeeze else 0.0))

    def _pattern_quality_b(self, eq_count: int, is_squeeze: bool) -> float:
        """Base pattern quality for Model B (liquidity sweep).

        More equal levels at the boundary = more liquidity = higher probability.

        Args:
            eq_count: Number of equal highs or lows at the swept boundary.
            is_squeeze: Whether a Bollinger squeeze was active.

        Returns:
            Pattern quality score in [0, 1].
        """
        # Equal levels: 0 → 0.5 base, 1 → 0.6, 2 → 0.7, 3+ → 0.8
        eq_score = min(0.8, 0.5 + eq_count * 0.1)
        return min(1.0, eq_score + (0.2 if is_squeeze else 0.0))

    # ------------------------------------------------------------------
    # Equal highs / lows detection
    # ------------------------------------------------------------------

    def _count_equal_levels(
        self,
        data: pd.DataFrame,
        ch: float,
        cl: float,
        consol_bars: int,
        atr_val: float,
    ) -> tuple[int, int]:
        """Count equal highs and equal lows within the consolidation window.

        Uses the ``swing_high`` / ``swing_low`` indicator columns when
        available. Falls back to raw bar highs and lows within the window.

        Two levels are "equal" if they are within ``_EQUAL_LEVEL_TICKS``
        ticks (``_DEFAULT_TICK`` points each) of the range boundary.

        Args:
            data: Full OHLCV DataFrame.
            ch: Consolidation range high.
            cl: Consolidation range low.
            consol_bars: Number of bars to look back.
            atr_val: Current ATR (used as fallback tolerance when tick size
                is unavailable — 2 ticks ≈ 0.5% of ATR for ES/NQ).

        Returns:
            Tuple of (equal_highs_count, equal_lows_count).
        """
        tolerance = _EQUAL_LEVEL_TICKS * _DEFAULT_TICK

        # Window spans the consolidation period (up to the penultimate bar).
        window = data.iloc[max(0, len(data) - 1 - consol_bars): len(data) - 1]
        if window.empty:
            return 0, 0

        if "swing_high" in window.columns:
            swing_highs = window["swing_high"].dropna()
            eq_highs = int((abs(swing_highs - ch) <= tolerance).sum())
        else:
            eq_highs = int((abs(window["high"] - ch) <= tolerance).sum())

        if "swing_low" in window.columns:
            swing_lows = window["swing_low"].dropna()
            eq_lows = int((abs(swing_lows - cl) <= tolerance).sum())
        else:
            eq_lows = int((abs(window["low"] - cl) <= tolerance).sum())

        return eq_highs, eq_lows

    # ------------------------------------------------------------------
    # Level confluence
    # ------------------------------------------------------------------

    def _level_confluence(
        self,
        price: float,
        levels: dict[str, float],
        atr: float,
    ) -> float:
        """Score how many key levels are near the given price.

        Args:
            price: Price to check (entry level).
            levels: Key levels dict with pdh, pdl, pdc, onh, onl, etc.
            atr: ATR for distance calculation.

        Returns:
            Confluence score in [0.3, 1.0].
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

    def _load_db(self, db_path: str) -> Any | None:
        """Lazily load ICTZonesDB, silently skipping if unavailable.

        Args:
            db_path: Path to the SQLite database file.

        Returns:
            ICTZonesDB instance or None if the import fails.
        """
        try:
            from core.ict_zones_db import ICTZonesDB
            return ICTZonesDB(db_path=db_path, table_name="consolidation_zones")
        except Exception:
            logger.debug(
                "ICTZonesDB unavailable — consolidation zones will not be persisted.",
                exc_info=True,
            )
            return None

    def _persist_zone(
        self,
        symbol: str,
        range_high: float,
        range_low: float,
        bar_count: int,
        eq_highs: int,
        eq_lows: int,
        breakout_direction: str,
        breakout_type: str,
        breakout_time: datetime,
    ) -> None:
        """Insert a detected consolidation zone into the database.

        Silently logs and continues on any database error so that a storage
        failure never interrupts the signal scanning loop.

        Args:
            symbol: Instrument symbol.
            range_high: Top of the consolidation range.
            range_low: Bottom of the consolidation range.
            bar_count: Number of bars in the consolidation.
            eq_highs: Equal-highs count at the top boundary.
            eq_lows: Equal-lows count at the bottom boundary.
            breakout_direction: "LONG" or "SHORT".
            breakout_type: "REAL_BREAKOUT" or "FAKE_BREAKOUT".
            breakout_time: Timestamp of the breakout / sweep bar.
        """
        if self._db is None:
            return
        try:
            self._db.insert({
                "symbol": symbol,
                "range_high": range_high,
                "range_low": range_low,
                "start_time": None,
                "end_time": breakout_time.isoformat(),
                "bar_count": bar_count,
                "equal_highs_count": eq_highs,
                "equal_lows_count": eq_lows,
                "breakout_direction": breakout_direction,
                "breakout_type": breakout_type,
                "breakout_time": breakout_time.isoformat(),
            })
        except Exception:
            logger.exception(
                "Failed to persist consolidation zone for %s (range %.2f–%.2f)",
                symbol, range_low, range_high,
            )

    def close(self) -> None:
        """Close the underlying database connection if open."""
        if self._db is not None:
            self._db.close()
