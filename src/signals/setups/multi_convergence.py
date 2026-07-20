"""Multi-instrument convergence setup detector.

Detects when ES AND NQ both give directional signals within a configurable
time window, both agreeing on direction. This is a macro-move confirmation
pattern: when two correlated instruments independently break in the same
direction within minutes of each other, the move is far more likely to
follow through than a single-instrument breakout.

Unlike other setups that operate on a single DataFrame, this setup requires
data from multiple instruments simultaneously. The scan() method receives
the full data dict keyed by instrument symbol.

Detection logic:
1. Require at least ES and NQ data.
2. For each instrument, check the last N bars for a directional bias
   (at least 3 of the last 5 bars closing in the same direction).
3. Both instruments must agree on direction.
4. The directional moves must have started within max_time_gap_minutes
   of each other.
5. Optional GC confirmation: gold dropping supports risk-on (longs),
   gold rising supports risk-off (shorts). This is a conviction boost.
6. Generate signal on the instrument with the cleaner individual setup.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)

# Minimum bars needed to evaluate directional bias.
_MIN_BARS = 10
# Number of recent bars to evaluate for directional consistency.
_DIRECTION_WINDOW = 5
# Minimum bars in agreement out of _DIRECTION_WINDOW.
_MIN_AGREEMENT = 3
# Minimum R:R ratio to emit a signal.
_MIN_RR = 1.5


class MultiConvergenceSetup(Setup):
    """Multi-instrument convergence detector (ES + NQ agreement)."""

    def __init__(self, max_time_gap_minutes: int = 10) -> None:
        """Initialize multi-convergence setup.

        Args:
            max_time_gap_minutes: Maximum time gap in minutes between the
                start of the directional move on ES vs NQ for the convergence
                to be considered valid.
        """
        self.max_time_gap_minutes = max_time_gap_minutes

    @property
    def name(self) -> SetupType:
        return SetupType.MULTI_CONVERGENCE

    def scan(
        self,
        data: pd.DataFrame | dict[str, pd.DataFrame],
        levels: dict[str, float] | dict[str, dict[str, float]],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for multi-instrument convergence.

        This setup is unique: it expects ``data`` as a dict mapping instrument
        symbols to their prepared DataFrames.  If ``data`` is a single
        DataFrame (the detector iterates per-instrument), the multi-instrument
        dict should be passed in ``context['all_data']`` and
        ``context['all_levels']`` so this setup can access all instruments.

        Args:
            data: Either a dict[str, DataFrame] keyed by instrument, or a
                single DataFrame (in which case context must supply
                'all_data').
            levels: Either a dict[str, dict] keyed by instrument, or a single
                instrument's levels dict (in which case context must supply
                'all_levels').
            context: Contextual info. Recognised keys:
                - 'all_data': dict[str, DataFrame] — full multi-instrument
                  data (used when the detector calls scan per-instrument).
                - 'all_levels': dict[str, dict[str, float]] — full levels.
                - 'session', 'regime', 'mtf_confluence', etc.

        Returns:
            List of Signal objects (0 or 1 signal).
        """
        # ----------------------------------------------------------------
        # Resolve the multi-instrument data dict.
        # ----------------------------------------------------------------
        if isinstance(data, dict):
            multi_data: dict[str, pd.DataFrame] = data
        else:
            multi_data = context.get("all_data", {})

        if isinstance(levels, dict) and levels and isinstance(next(iter(levels.values()), None), dict):
            multi_levels: dict[str, dict[str, float]] = levels  # type: ignore[assignment]
        else:
            multi_levels = context.get("all_levels", {})

        # ----------------------------------------------------------------
        # Gate: need both ES and NQ.
        # ----------------------------------------------------------------
        es_df = multi_data.get("ES")
        nq_df = multi_data.get("NQ")

        if es_df is None or nq_df is None:
            return []
        if es_df.empty or nq_df.empty:
            return []
        if len(es_df) < _MIN_BARS or len(nq_df) < _MIN_BARS:
            return []

        # Verify required columns exist.
        for df_label, df in [("ES", es_df), ("NQ", nq_df)]:
            required = {"open", "high", "low", "close", "volume"}
            missing = required - set(df.columns)
            if missing:
                logger.warning(
                    "MultiConvergence: %s data missing columns %s", df_label, missing
                )
                return []

        # ----------------------------------------------------------------
        # 1. Determine directional bias for each instrument.
        # ----------------------------------------------------------------
        es_direction, es_start_ts, es_strength = self._directional_bias(es_df)
        nq_direction, nq_start_ts, nq_strength = self._directional_bias(nq_df)

        if es_direction is None or nq_direction is None:
            return []

        # ----------------------------------------------------------------
        # 2. Both must agree on direction.
        # ----------------------------------------------------------------
        if es_direction != nq_direction:
            return []

        direction = es_direction

        # ----------------------------------------------------------------
        # 3. Time gap check: directional moves must start within window.
        # ----------------------------------------------------------------
        if es_start_ts is None or nq_start_ts is None:
            return []

        time_gap = abs((es_start_ts - nq_start_ts).total_seconds()) / 60.0
        if time_gap > self.max_time_gap_minutes:
            return []

        # ----------------------------------------------------------------
        # 4. Optional GC confirmation.
        # ----------------------------------------------------------------
        gc_confirms, gc_note = self._check_gc_confirmation(
            multi_data.get("GC"), direction
        )

        # ----------------------------------------------------------------
        # 5. Pick the instrument with the cleaner setup.
        # ----------------------------------------------------------------
        es_quality = self._instrument_quality(es_df, direction, multi_levels.get("ES", {}))
        nq_quality = self._instrument_quality(nq_df, direction, multi_levels.get("NQ", {}))

        if es_quality >= nq_quality:
            trade_instrument = "ES"
            trade_df = es_df
            trade_levels = multi_levels.get("ES", {})
            other_instrument = "NQ"
            other_quality = nq_quality
        else:
            trade_instrument = "NQ"
            trade_df = nq_df
            trade_levels = multi_levels.get("NQ", {})
            other_instrument = "ES"
            other_quality = es_quality

        # ----------------------------------------------------------------
        # 6. Compute entry, stop, target.
        # ----------------------------------------------------------------
        last_bar = trade_df.iloc[-1]
        entry = float(last_bar["close"])
        recent = trade_df.iloc[-_MIN_BARS:]
        atr = float(last_bar["atr"]) if "atr" in trade_df.columns else None

        if direction == Direction.LONG:
            stop = float(recent["low"].min())
            if atr and (entry - stop) < 0.3 * atr:
                stop = entry - 0.5 * atr
        else:
            stop = float(recent["high"].max())
            if atr and (stop - entry) < 0.3 * atr:
                stop = entry + 0.5 * atr

        risk = abs(entry - stop)
        if risk <= 0:
            return []

        # Target: next key level in direction, or 2:1 R minimum.
        target = self._find_target(
            entry, stop, direction, trade_levels, risk
        )
        rr = abs(target - entry) / risk if risk > 0 else 0.0

        if rr < _MIN_RR:
            target = entry + risk * 2.0 if direction == Direction.LONG else entry - risk * 2.0
            rr = 2.0

        # ----------------------------------------------------------------
        # 7. Score.
        # ----------------------------------------------------------------
        scores = self._score(
            time_gap=time_gap,
            es_strength=es_strength,
            nq_strength=nq_strength,
            gc_confirms=gc_confirms,
            trade_df=trade_df,
            trade_levels=trade_levels,
            direction=direction,
            rr=rr,
            context=context,
        )

        # ----------------------------------------------------------------
        # 8. Build notes.
        # ----------------------------------------------------------------
        ts = trade_df.index[-1]
        dir_label = "LONG" if direction == Direction.LONG else "SHORT"
        break_word = "broke higher" if direction == Direction.LONG else "broke lower"

        # Volume info for the traded instrument.
        vol_ratio = self._volume_ratio(trade_df)
        vol_str = f"{vol_ratio:.1f}x volume" if vol_ratio else "avg volume"

        # Key level context for both instruments.
        es_level_note = self._nearest_level_note(es_df, multi_levels.get("ES", {}))
        nq_level_note = self._nearest_level_note(nq_df, multi_levels.get("NQ", {}))

        regime_str = context.get("regime", "N/A")

        notes = (
            f"Multi-instrument convergence {dir_label} -- ES and NQ both {break_word} "
            f"within {time_gap:.0f} minutes. "
            f"ES {es_level_note} with {self._volume_ratio(es_df):.1f}x volume. "
            f"NQ {nq_level_note}. "
            f"Gold {'confirming (risk-on)' if gc_confirms and direction == Direction.LONG else 'confirming (risk-off)' if gc_confirms else gc_note}. "
            f"Macro move in progress. Trading {trade_instrument} (cleaner setup). "
            f"Entry {entry:.2f} -> Stop {stop:.2f} -> Target {target:.2f} "
            f"(R:R {rr:.1f}). Regime: {regime_str}"
        )

        signal = Signal(
            timestamp=ts,
            instrument=trade_instrument,
            setup_type=SetupType.MULTI_CONVERGENCE,
            direction=direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

        return [signal]

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup."""
        return {
            "max_time_gap_minutes": self.max_time_gap_minutes,
            "direction_window": _DIRECTION_WINDOW,
            "min_agreement": _MIN_AGREEMENT,
            "min_rr": _MIN_RR,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _directional_bias(
        df: pd.DataFrame,
    ) -> tuple[Direction | None, pd.Timestamp | None, float]:
        """Determine if the instrument shows a clear directional move.

        Examines the last ``_DIRECTION_WINDOW`` bars. If at least
        ``_MIN_AGREEMENT`` of them close in the same direction relative to
        their open, the instrument has a directional bias.

        Args:
            df: Prepared OHLCV DataFrame with DatetimeIndex.

        Returns:
            Tuple of (direction, timestamp of first directional bar, strength).
            strength is the fraction of bars in agreement (e.g. 4/5 = 0.8).
            Returns (None, None, 0.0) if no bias detected.
        """
        if len(df) < _DIRECTION_WINDOW:
            return None, None, 0.0

        recent = df.iloc[-_DIRECTION_WINDOW:]
        bullish = (recent["close"] > recent["open"]).values
        bearish = (recent["close"] < recent["open"]).values

        bull_count = int(bullish.sum())
        bear_count = int(bearish.sum())

        if bull_count >= _MIN_AGREEMENT:
            direction = Direction.LONG
            count = bull_count
            # Find first bullish bar in the window.
            mask = bullish
        elif bear_count >= _MIN_AGREEMENT:
            direction = Direction.SHORT
            count = bear_count
            mask = bearish
        else:
            return None, None, 0.0

        strength = count / _DIRECTION_WINDOW

        # Timestamp of the first directional bar in the window.
        first_idx = None
        for j, val in enumerate(mask):
            if val:
                first_idx = recent.index[j]
                break

        return direction, first_idx, strength

    @staticmethod
    def _check_gc_confirmation(
        gc_df: pd.DataFrame | None,
        direction: Direction,
    ) -> tuple[bool, str]:
        """Check if gold futures confirm the ES/NQ directional bias.

        Gold dropping = risk-on environment (supports longs).
        Gold rising = risk-off environment (supports shorts).

        Args:
            gc_df: Gold futures DataFrame (may be None).
            direction: The agreed-upon direction from ES/NQ.

        Returns:
            Tuple of (confirms: bool, note: str describing GC state).
        """
        if gc_df is None or gc_df.empty or len(gc_df) < _DIRECTION_WINDOW:
            return False, "flat (no GC data)"

        recent = gc_df.iloc[-_DIRECTION_WINDOW:]
        gc_move = float(recent["close"].iloc[-1] - recent["close"].iloc[0])

        if abs(gc_move) < 0.5:
            return False, "flat (neutral, not risk-off)"

        gc_dropping = gc_move < 0
        gc_rising = gc_move > 0

        if direction == Direction.LONG and gc_dropping:
            return True, "dropping (risk-on, supports longs)"
        if direction == Direction.SHORT and gc_rising:
            return True, "rising (risk-off, supports shorts)"

        # GC moving against the direction -- headwind but not a blocker.
        if gc_dropping:
            return False, "dropping (counter to short bias)"
        return False, "rising (counter to long bias)"

    @staticmethod
    def _instrument_quality(
        df: pd.DataFrame,
        direction: Direction,
        inst_levels: dict[str, float],
    ) -> float:
        """Score instrument quality for deciding which to trade.

        Higher is better. Considers:
        - Volume ratio (breakout volume vs recent average).
        - Proximity to key levels (trading near a level = cleaner setup).
        - Candle body ratio (full bodies > doji-like candles).

        Args:
            df: Prepared DataFrame for the instrument.
            direction: Expected trade direction.
            inst_levels: Key levels dict for the instrument.

        Returns:
            Quality score (0.0 - 1.0).
        """
        if df.empty or len(df) < _DIRECTION_WINDOW:
            return 0.0

        recent = df.iloc[-_DIRECTION_WINDOW:]
        quality = 0.0

        # Volume ratio contribution (0-0.4).
        if "volume" in df.columns:
            avg_vol = df["volume"].iloc[-20:].mean() if len(df) >= 20 else df["volume"].mean()
            if avg_vol > 0:
                last_vol = float(recent["volume"].iloc[-1])
                vol_ratio = last_vol / avg_vol
                quality += min(0.4, (vol_ratio / 2.0) * 0.4)

        # Candle body quality: recent directional bars should have large bodies (0-0.3).
        body_ratios = []
        for i in range(len(recent)):
            bar = recent.iloc[i]
            candle_range = bar["high"] - bar["low"]
            if candle_range > 0:
                body = abs(bar["close"] - bar["open"])
                body_ratios.append(body / candle_range)
        if body_ratios:
            avg_body = float(np.mean(body_ratios))
            quality += avg_body * 0.3

        # Key level proximity contribution (0-0.3).
        if inst_levels:
            current_price = float(recent["close"].iloc[-1])
            atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else None
            if atr and atr > 0:
                for level_name, level_val in inst_levels.items():
                    if isinstance(level_val, (int, float)):
                        distance = abs(current_price - level_val) / atr
                        if distance < 1.0:
                            quality += 0.3 * (1.0 - distance)
                            break  # count nearest level only

        return min(1.0, quality)

    @staticmethod
    def _volume_ratio(df: pd.DataFrame) -> float:
        """Calculate the volume ratio of the last bar vs 20-bar average.

        Args:
            df: OHLCV DataFrame.

        Returns:
            Ratio (e.g. 1.5 means 50% above average). Returns 1.0 if
            volume data is unavailable.
        """
        if "volume" not in df.columns or df.empty:
            return 1.0
        lookback = min(20, len(df))
        avg = df["volume"].iloc[-lookback:].mean()
        if avg <= 0:
            return 1.0
        return float(df["volume"].iloc[-1] / avg)

    @staticmethod
    def _nearest_level_note(df: pd.DataFrame, inst_levels: dict[str, float]) -> str:
        """Build a short note about the nearest key level.

        Args:
            df: Instrument DataFrame.
            inst_levels: Key levels dict.

        Returns:
            e.g. "above PDH" or "near ONH".
        """
        if df.empty or not inst_levels:
            return "no key level data"

        current = float(df["close"].iloc[-1])
        nearest_name = None
        nearest_dist = float("inf")
        nearest_val = 0.0

        for lname, lval in inst_levels.items():
            if not isinstance(lval, (int, float)):
                continue
            dist = abs(current - lval)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_name = lname
                nearest_val = lval

        if nearest_name is None:
            return "no key level data"

        relation = "above" if current > nearest_val else "below" if current < nearest_val else "at"
        return f"{relation} {nearest_name.upper()}"

    @staticmethod
    def _find_target(
        entry: float,
        stop: float,
        direction: Direction,
        levels: dict[str, float],
        risk: float,
    ) -> float:
        """Find the best target price from key levels or default to 2:1 R.

        Looks for the nearest key level beyond entry in the trade direction
        that provides at least 2:1 R. Falls back to 2x risk from entry.

        Args:
            entry: Entry price.
            stop: Stop price.
            direction: Trade direction.
            levels: Key levels dict for the instrument.
            risk: Dollar risk (|entry - stop|).

        Returns:
            Target price.
        """
        candidates: list[float] = []

        for lname, lval in levels.items():
            if not isinstance(lval, (int, float)):
                continue
            if direction == Direction.LONG and lval > entry:
                if (lval - entry) >= risk * 2.0:
                    candidates.append(lval)
            elif direction == Direction.SHORT and lval < entry:
                if (entry - lval) >= risk * 2.0:
                    candidates.append(lval)

        if candidates:
            if direction == Direction.LONG:
                return min(candidates)  # nearest target above entry
            else:
                return max(candidates)  # nearest target below entry

        # Default: 2x risk from entry.
        if direction == Direction.LONG:
            return entry + risk * 2.0
        return entry - risk * 2.0

    def _score(
        self,
        time_gap: float,
        es_strength: float,
        nq_strength: float,
        gc_confirms: bool,
        trade_df: pd.DataFrame,
        trade_levels: dict[str, float],
        direction: Direction,
        rr: float,
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Calculate the score breakdown for this signal.

        Args:
            time_gap: Minutes between ES and NQ directional-move starts.
            es_strength: ES directional strength (0.0-1.0).
            nq_strength: NQ directional strength (0.0-1.0).
            gc_confirms: Whether gold confirms the direction.
            trade_df: DataFrame of the instrument being traded.
            trade_levels: Key levels for the traded instrument.
            direction: Trade direction.
            rr: Risk-reward ratio.
            context: Context dict.

        Returns:
            Score breakdown dict with all 6 standard dimensions.
        """
        # Pattern quality: how synchronized are the moves?
        # Tighter time gap = higher score. Perfect sync (0 min) = 1.0.
        gap_score = max(0.0, 1.0 - (time_gap / self.max_time_gap_minutes))
        # Also factor in agreement strength from both instruments.
        avg_strength = (es_strength + nq_strength) / 2.0
        pattern = gap_score * 0.6 + avg_strength * 0.4
        # GC confirmation bonus.
        if gc_confirms:
            pattern = min(1.0, pattern + 0.1)

        # Level confluence: are both instruments near key levels?
        confluence = 0.3  # base for multi-instrument agreement itself
        if trade_levels:
            current = float(trade_df["close"].iloc[-1])
            atr = float(trade_df["atr"].iloc[-1]) if "atr" in trade_df.columns else None
            if atr and atr > 0:
                near_count = 0
                for lname, lval in trade_levels.items():
                    if isinstance(lval, (int, float)):
                        if abs(current - lval) / atr < 1.0:
                            near_count += 1
                confluence += min(0.7, near_count * 0.15)
        confluence = min(1.0, confluence)

        # Volume confirmation: is volume above average on BOTH instruments?
        vol_ratio_trade = self._volume_ratio(trade_df)
        volume = min(1.0, vol_ratio_trade / 2.0)  # 2x avg = 1.0 score

        # Context alignment: session, regime.
        ctx = 0.4  # base
        session = context.get("session", "")
        if session in ("NY_OPEN",):
            ctx += 0.3
        elif session in ("AFTERNOON",):
            ctx += 0.15
        regime = context.get("regime", "")
        if regime == "TRENDING":
            ctx += 0.2
        ctx = min(1.0, ctx)

        # Risk/reward.
        rr_score = min(1.0, rr / 3.0)

        # MTF confluence.
        mtf_mapping = {
            "STRONG": 1.0,
            "MODERATE": 0.7,
            "WEAK": 0.4,
            "CONFLICTING": 0.1,
        }
        mtf_val = mtf_mapping.get(
            str(context.get("mtf_confluence", "WEAK")), 0.4
        )

        return {
            "pattern_quality": round(min(1.0, pattern), 4),
            "level_confluence": round(min(1.0, confluence), 4),
            "volume_confirmation": round(min(1.0, volume), 4),
            "context_alignment": round(min(1.0, ctx), 4),
            "risk_reward": round(min(1.0, rr_score), 4),
            "mtf_confluence": round(min(1.0, mtf_val), 4),
        }
