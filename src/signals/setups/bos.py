"""Break of Structure (BoS) setup detector.

STATUS: CALIBRATING (2026-03-19)
No backtest data yet. Pending first run to populate tier_lookup.

ICT concept: BoS marks a CONTINUATION of the prevailing structure — price
breaks a prior swing high (in an uptrend) or a prior swing low (in a
downtrend), confirming the trend is still intact.
This is the counterpart to CHoCH: CHoCH = reversal, BoS = continuation.

Detection logic:
1. Track the prevailing structure via swing highs and lows.
   - Bullish structure: sequence of Higher Highs (HH) + Higher Lows (HL)
   - Bearish structure: sequence of Lower Highs (LH) + Lower Lows (LL)
2. BoS event — trend continuation:
   - Bullish BoS: in BULLISH structure, close ABOVE the most recent swing
     High → new HH confirms continuation.
   - Bearish BoS: in BEARISH structure, close BELOW the most recent swing
     Low → new LL confirms continuation.
3. Wait for a pullback that RETESTS the broken swing level:
   - Bullish: low pulls back within proximity_atr of the broken swing high
     AND closes above it (former resistance becomes support).
   - Bearish: high rallies within proximity_atr of the broken swing low
     AND closes below it (former support becomes resistance).
4. Consecutive BoS count: each successive confirmed BoS in the same
   direction boosts pattern_quality (0.6 base + 0.1 per extra, cap 1.0).
5. One signal per BoS level (dedup via `_triggered_levels` set).
6. Stop: below most recent Higher Low (bullish) or above most recent Lower
   High (bearish) + ATR*stop_buffer_atr.
7. TP1=1R, TP2=projection of previous swing size, TP3=next key level.

Scoring boosters:
- Consecutive BoS count → pattern_quality higher
- Volume spike on the BoS break → institutional confirmation
- FVG at the breakout point → level_confluence boost
- NY_OPEN / AFTERNOON session → context boost
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "signals.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bos_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL DEFAULT '5min',
    direction TEXT NOT NULL,
    break_price REAL NOT NULL,
    break_time TEXT NOT NULL,
    swing_broken_price REAL NOT NULL,
    previous_structure TEXT NOT NULL,
    retest_price REAL,
    retest_time TEXT,
    consecutive_bos_count INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'PENDING'
);
"""

_BULLISH = "BULLISH"
_BEARISH = "BEARISH"


class BoSSetup(Setup):
    """Break of Structure (BoS) retest entry detector.

    Identifies confirmed continuation BoS events and waits for price to
    retest the broken swing level before entering in the trend direction.
    Tracks consecutive BoS count to boost conviction on strong trends.
    Only one signal is emitted per BoS level to prevent double-triggering.
    """

    def __init__(
        self,
        retest_proximity_atr: float = 0.5,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        max_bos_age_bars: int = 50,
        swing_lookback: int = 5,
        db_path: str | None = None,
    ) -> None:
        """Initialize BoS setup.

        Args:
            retest_proximity_atr: How close bar must come to the BoS level
                (in ATR units) to qualify as a retest.
            stop_buffer_atr: Extra ATR buffer added to stop beyond the most
                recent HL (bullish) or LH (bearish).
            min_rr: Minimum risk:reward ratio to emit a signal.
            max_bos_age_bars: Maximum bars to look back for a BoS event.
            swing_lookback: Bars on each side required to confirm a swing point.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to the project root.
        """
        self.retest_proximity_atr = retest_proximity_atr
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_bos_age_bars = max_bos_age_bars
        self.swing_lookback = swing_lookback

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

        # Track which BoS price levels have already fired a signal this session
        self._triggered_levels: set[float] = set()

    @property
    def name(self) -> SetupType:
        """The setup type identifier."""
        return SetupType.BOS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for BoS retest entries.

        Args:
            data: OHLCV DataFrame with indicator columns already computed.
                Required: open, high, low, close, volume, atr.
                Optional (used for scoring): swing_high (float),
                swing_low (float), fvg_in_bullish_zone,
                fvg_in_bearish_zone, structure_direction (str).
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, etc.).
            context: Context dict. Must include 'instrument'. Optional:
                'session', 'regime', 'mtf_confluence'.

        Returns:
            List containing at most one Signal object per scan call.
        """
        instrument = context.get("instrument", "ES")

        required = {"open", "high", "low", "close", "volume", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < max(10, self.swing_lookback * 2 + 1):
            return []

        # Clamp lookback to today's session
        lookback_start = clamp_scan_start_to_today(
            data, max(0, len(data) - self.max_bos_age_bars)
        )
        lookback = data.iloc[lookback_start:]

        if len(lookback) < self.swing_lookback * 2 + 3:
            return []

        bos_events = self._find_bos_events(data, lookback)
        if not bos_events:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        for event in bos_events:
            if signals:
                break

            bos_price: float = event["break_price"]
            bos_ts: Any = event["break_time"]
            new_direction: str = event["direction"]
            stop_ref: float = event["stop_ref"]       # HL for bullish, LH for bearish
            consecutive_count: int = event["consecutive_bos_count"]
            prev_swing_size: float = event["prev_swing_size"]  # for TP2 projection
            sw_broken: float = event["swing_broken_price"]
            bos_bar_vol: float = event.get("bos_bar_volume", 0.0)

            if bos_price in self._triggered_levels:
                continue

            # Only scan bars AFTER the BoS event
            try:
                bos_loc = lookback.index.get_loc(bos_ts)
            except KeyError:
                continue
            post_bos = lookback.iloc[bos_loc + 1:]
            if post_bos.empty:
                continue

            for j in range(len(post_bos)):
                if signals:
                    break
                bar = post_bos.iloc[j]
                ts = post_bos.index[j]

                atr_val = bar.get("atr", 0)
                if pd.isna(atr_val) or atr_val <= 0:
                    continue

                proximity = self.retest_proximity_atr * atr_val

                if new_direction == _BULLISH:
                    sig = self._check_bullish_retest(
                        bar=bar,
                        ts=ts,
                        bos_price=bos_price,
                        bos_ts=bos_ts,
                        stop_ref=stop_ref,
                        sw_broken=sw_broken,
                        consecutive_count=consecutive_count,
                        prev_swing_size=prev_swing_size,
                        bos_bar_vol=bos_bar_vol,
                        proximity=proximity,
                        atr_val=atr_val,
                        data=data,
                        rolling_avg_vol=rolling_avg_vol,
                        levels=levels,
                        context=context,
                        instrument=instrument,
                    )
                    if sig:
                        signals.append(sig)
                elif new_direction == _BEARISH:
                    sig = self._check_bearish_retest(
                        bar=bar,
                        ts=ts,
                        bos_price=bos_price,
                        bos_ts=bos_ts,
                        stop_ref=stop_ref,
                        sw_broken=sw_broken,
                        consecutive_count=consecutive_count,
                        prev_swing_size=prev_swing_size,
                        bos_bar_vol=bos_bar_vol,
                        proximity=proximity,
                        atr_val=atr_val,
                        data=data,
                        rolling_avg_vol=rolling_avg_vol,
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
            "retest_proximity_atr": self.retest_proximity_atr,
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "max_bos_age_bars": self.max_bos_age_bars,
            "swing_lookback": self.swing_lookback,
        }

    # ------------------------------------------------------------------
    # BoS event detection
    # ------------------------------------------------------------------

    def _find_bos_events(
        self,
        full_data: pd.DataFrame,
        lookback: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Identify BoS events in the lookback window.

        Args:
            full_data: Complete OHLCV DataFrame.
            lookback: Session-clamped lookback slice.

        Returns:
            List of event dicts sorted most-recent first, with keys:
            break_price, break_time, direction, stop_ref,
            consecutive_bos_count, prev_swing_size, swing_broken_price,
            bos_bar_volume.
        """
        events = self._derive_bos_locally(lookback)
        return events

    def _derive_bos_locally(
        self, lookback: pd.DataFrame
    ) -> list[dict[str, Any]]:
        """Derive BoS events purely from OHLCV data.

        Computes local swing highs/lows, then walks through them to identify
        when price makes a SAME-DIRECTION structure continuation break.
        Counts consecutive BoS events in the same direction to track conviction.

        Args:
            lookback: Session-clamped OHLCV slice.

        Returns:
            List of event dicts (most recent first).
        """
        n = self.swing_lookback
        highs = lookback["high"].values
        lows = lookback["low"].values
        closes = lookback["close"].values

        # Identify swing highs and lows
        swing_highs: list[tuple[int, float]] = []
        swing_lows: list[tuple[int, float]] = []

        for i in range(n, len(lookback) - n):
            h = highs[i]
            lo = lows[i]
            if all(h >= highs[i - k] for k in range(1, n + 1)) and all(
                h >= highs[i + k] for k in range(1, n + 1)
            ):
                swing_highs.append((i, h))
            if all(lo <= lows[i - k] for k in range(1, n + 1)) and all(
                lo <= lows[i + k] for k in range(1, n + 1)
            ):
                swing_lows.append((i, lo))

        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return []

        events: list[dict[str, Any]] = []

        # ── Bullish BoS: bullish structure (HH+HL) + close above last swing high ──
        # Confirm bullish structure: last two swing highs form HH (sh[-1] > sh[-2])
        # AND last two swing lows form HL (sl[-1] > sl[-2])
        if swing_highs[-1][1] > swing_highs[-2][1] and swing_lows[-1][1] > swing_lows[-2][1]:
            # Confirmed bullish structure — look for close above the last swing high
            sh_iloc, sh_price = swing_highs[-1]
            for i in range(sh_iloc + 1, len(lookback)):
                if closes[i] > sh_price:
                    bos_ts = lookback.index[i]
                    bos_vol = float(lookback.iloc[i]["volume"])
                    # Stop reference: most recent Higher Low (last swing low)
                    sl_candidates = [sl for sl in swing_lows if sl[0] < i]
                    stop_ref = sl_candidates[-1][1] if sl_candidates else float(lows[i])
                    # Prev swing size for TP2 projection
                    prev_swing_size = (
                        swing_highs[-1][1] - swing_lows[-1][1]
                        if swing_lows[-1][0] < swing_highs[-1][0]
                        else swing_highs[-1][1] - swing_lows[-2][1]
                    )
                    # Count consecutive bullish BoS
                    consec = self._count_consecutive_bos(
                        swing_highs, direction=_BULLISH
                    )
                    events.append({
                        "break_price": sh_price,
                        "break_time": bos_ts,
                        "direction": _BULLISH,
                        "stop_ref": stop_ref,
                        "consecutive_bos_count": consec,
                        "prev_swing_size": max(0.0, prev_swing_size),
                        "swing_broken_price": sh_price,
                        "bos_bar_volume": bos_vol,
                    })
                    break

        # ── Bearish BoS: bearish structure (LH+LL) + close below last swing low ──
        if swing_lows[-1][1] < swing_lows[-2][1] and swing_highs[-1][1] < swing_highs[-2][1]:
            # Confirmed bearish structure — look for close below the last swing low
            sl_iloc, sl_price = swing_lows[-1]
            for i in range(sl_iloc + 1, len(lookback)):
                if closes[i] < sl_price:
                    bos_ts = lookback.index[i]
                    bos_vol = float(lookback.iloc[i]["volume"])
                    # Stop reference: most recent Lower High (last swing high)
                    sh_candidates = [sh for sh in swing_highs if sh[0] < i]
                    stop_ref = sh_candidates[-1][1] if sh_candidates else float(highs[i])
                    prev_swing_size = (
                        swing_highs[-1][1] - swing_lows[-1][1]
                        if swing_highs[-1][0] < swing_lows[-1][0]
                        else swing_highs[-2][1] - swing_lows[-1][1]
                    )
                    consec = self._count_consecutive_bos(
                        swing_lows, direction=_BEARISH
                    )
                    events.append({
                        "break_price": sl_price,
                        "break_time": bos_ts,
                        "direction": _BEARISH,
                        "stop_ref": stop_ref,
                        "consecutive_bos_count": consec,
                        "prev_swing_size": max(0.0, prev_swing_size),
                        "swing_broken_price": sl_price,
                        "bos_bar_volume": bos_vol,
                    })
                    break

        if events:
            events.sort(key=lambda e: e["break_time"], reverse=True)
        return events

    @staticmethod
    def _count_consecutive_bos(
        swing_points: list[tuple[int, float]],
        direction: str,
    ) -> int:
        """Count how many consecutive BoS events have occurred in the same direction.

        For bullish BoS, counts how many successive swing highs are higher than
        the previous one. For bearish BoS, counts successive lower swing lows.

        Args:
            swing_points: Ordered list of (iloc, price) tuples.
            direction: "BULLISH" or "BEARISH".

        Returns:
            Integer count >= 1.
        """
        if len(swing_points) < 2:
            return 1

        count = 1
        # Walk from the most recent backward
        for i in range(len(swing_points) - 1, 0, -1):
            curr = swing_points[i][1]
            prev = swing_points[i - 1][1]
            if direction == _BULLISH and curr > prev:
                count += 1
            elif direction == _BEARISH and curr < prev:
                count += 1
            else:
                break
        return count

    # ------------------------------------------------------------------
    # Retest checkers
    # ------------------------------------------------------------------

    def _check_bullish_retest(
        self,
        bar: pd.Series,
        ts: Any,
        bos_price: float,
        bos_ts: Any,
        stop_ref: float,
        sw_broken: float,
        consecutive_count: int,
        prev_swing_size: float,
        bos_bar_vol: float,
        proximity: float,
        atr_val: float,
        data: pd.DataFrame,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Check whether this bar is a valid bullish BoS retest entry.

        Conditions:
        - Bar's low pulls back within proximity of bos_price (former resistance).
        - Bar's close > bos_price (confirmed as new support).

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of the current bar.
            bos_price: The broken swing high now acting as support.
            bos_ts: Timestamp of the BoS bar (for logging).
            stop_ref: The most recent Higher Low (stop placement reference).
            sw_broken: The swing high that was broken (same as bos_price).
            consecutive_count: Number of consecutive bullish BoS events.
            prev_swing_size: Size of the previous swing for TP2 projection.
            bos_bar_vol: Volume on the BoS candle (for scoring).
            proximity: ATR-based proximity threshold.
            atr_val: Current ATR value.
            data: Full OHLCV DataFrame.
            rolling_avg_vol: Pre-computed rolling average volume series.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.

        Returns:
            Signal if all conditions met, else None.
        """
        low_touch = bar["low"] <= bos_price + proximity
        close_above = bar["close"] > bos_price
        if not (low_touch and close_above):
            return None

        entry = float(bar["close"])

        # Stop: below the most recent Higher Low
        stop = stop_ref - self.stop_buffer_atr * atr_val
        risk = entry - stop
        if risk <= 0:
            return None

        # TP2 = entry + projection of previous swing size
        tp2_candidate = entry + prev_swing_size if prev_swing_size > 0 else entry + risk * 2.0
        target = self._find_target_above(entry, levels, atr_val, risk, data, tp2_candidate)
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = bar["low"] <= bos_price + 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bullish_zone", False))

        scores = self._score(
            bos_price=bos_price,
            atr_val=atr_val,
            rr=rr,
            bos_bar_vol=bos_bar_vol,
            retest_vol=float(bar["volume"]),
            avg_vol=float(avg_vol),
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            consecutive_count=consecutive_count,
            direction=_BULLISH,
            levels=levels,
            context=context,
        )

        self._triggered_levels.add(bos_price)
        self._log_bos_event(
            symbol=instrument,
            direction=_BULLISH,
            break_price=bos_price,
            break_time=str(bos_ts),
            swing_broken_price=sw_broken,
            previous_structure=_BULLISH,
            retest_price=float(bar["low"]),
            retest_time=str(ts),
            consecutive_bos_count=consecutive_count,
        )

        notes = (
            f"BoS bullish — continuation: swing high at {bos_price:.2f} broken "
            f"(new Higher High), now acting as support. "
            f"Bar low {bar['low']:.2f} pulled back within "
            f"{abs(bar['low'] - bos_price):.2f} pts, "
            f"closed at {entry:.2f} (held support). "
            f"Consecutive BoS count: {consecutive_count}. "
            f"Stop {stop:.2f} (below HL {stop_ref:.2f}) → "
            f"Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG at retest: {has_fvg}. Tight retest: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        sig = Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.BOS,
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

    def _check_bearish_retest(
        self,
        bar: pd.Series,
        ts: Any,
        bos_price: float,
        bos_ts: Any,
        stop_ref: float,
        sw_broken: float,
        consecutive_count: int,
        prev_swing_size: float,
        bos_bar_vol: float,
        proximity: float,
        atr_val: float,
        data: pd.DataFrame,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Check whether this bar is a valid bearish BoS retest entry.

        Conditions:
        - Bar's high rallies within proximity of bos_price (former support).
        - Bar's close < bos_price (confirmed as new resistance).

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of the current bar.
            bos_price: The broken swing low now acting as resistance.
            bos_ts: Timestamp of the BoS bar (for logging).
            stop_ref: The most recent Lower High (stop placement reference).
            sw_broken: The swing low that was broken (same as bos_price).
            consecutive_count: Number of consecutive bearish BoS events.
            prev_swing_size: Size of the previous swing for TP2 projection.
            bos_bar_vol: Volume on the BoS candle (for scoring).
            proximity: ATR-based proximity threshold.
            atr_val: Current ATR value.
            data: Full OHLCV DataFrame.
            rolling_avg_vol: Pre-computed rolling average volume series.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.

        Returns:
            Signal if all conditions met, else None.
        """
        high_touch = bar["high"] >= bos_price - proximity
        close_below = bar["close"] < bos_price
        if not (high_touch and close_below):
            return None

        entry = float(bar["close"])

        # Stop: above the most recent Lower High
        stop = stop_ref + self.stop_buffer_atr * atr_val
        risk = stop - entry
        if risk <= 0:
            return None

        tp2_candidate = entry - prev_swing_size if prev_swing_size > 0 else entry - risk * 2.0
        target = self._find_target_below(entry, levels, atr_val, risk, data, tp2_candidate)
        rr = (entry - target) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = bar["high"] >= bos_price - 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bearish_zone", False))

        scores = self._score(
            bos_price=bos_price,
            atr_val=atr_val,
            rr=rr,
            bos_bar_vol=bos_bar_vol,
            retest_vol=float(bar["volume"]),
            avg_vol=float(avg_vol),
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            consecutive_count=consecutive_count,
            direction=_BEARISH,
            levels=levels,
            context=context,
        )

        self._triggered_levels.add(bos_price)
        self._log_bos_event(
            symbol=instrument,
            direction=_BEARISH,
            break_price=bos_price,
            break_time=str(bos_ts),
            swing_broken_price=sw_broken,
            previous_structure=_BEARISH,
            retest_price=float(bar["high"]),
            retest_time=str(ts),
            consecutive_bos_count=consecutive_count,
        )

        notes = (
            f"BoS bearish — continuation: swing low at {bos_price:.2f} broken "
            f"(new Lower Low), now acting as resistance. "
            f"Bar high {bar['high']:.2f} pulled back within "
            f"{abs(bar['high'] - bos_price):.2f} pts, "
            f"closed at {entry:.2f} (held resistance). "
            f"Consecutive BoS count: {consecutive_count}. "
            f"Stop {stop:.2f} (above LH {stop_ref:.2f}) → "
            f"Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG at retest: {has_fvg}. Tight retest: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        sig = Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.BOS,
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
    # Scoring
    # ------------------------------------------------------------------

    def _score(
        self,
        bos_price: float,
        atr_val: float,
        rr: float,
        bos_bar_vol: float,
        retest_vol: float,
        avg_vol: float,
        tight_retest: bool,
        has_fvg: bool,
        consecutive_count: int,
        direction: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> dict[str, float]:
        """Compute six-dimension score breakdown for a BoS signal.

        Args:
            bos_price: The broken swing level price.
            atr_val: Current ATR value.
            rr: Risk:reward ratio.
            bos_bar_vol: Volume on the BoS break bar.
            retest_vol: Volume on the retest bar.
            avg_vol: Rolling 20-bar average volume.
            tight_retest: Whether the retest came within 0.3 ATR.
            has_fvg: Whether an FVG exists at the retest zone.
            consecutive_count: Number of consecutive BoS events (>=1).
            direction: "BULLISH" or "BEARISH".
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Dict with six scoring dimensions, each 0.0–1.0.
        """
        # -- Pattern quality --
        # Base 0.6; +0.1 per additional consecutive BoS (cap 1.0).
        # Each extra BoS confirms the trend is strong (institutional flow).
        pattern = min(1.0, 0.6 + (consecutive_count - 1) * 0.1)
        if has_fvg:
            pattern = min(1.0, pattern + 0.1)
        elif tight_retest:
            pattern = min(1.0, pattern + 0.05)

        # -- Level confluence --
        confluence = self._level_confluence(bos_price, levels, atr_val)
        # FVG at breakout zone adds to confluence
        if has_fvg:
            confluence = min(1.0, confluence + 0.15)

        # -- Volume confirmation --
        # BoS break bar should have ABOVE-average volume (institutional participation).
        # Retest bar should have BELOW-average volume (healthy pullback).
        bos_vol_ratio = bos_bar_vol / avg_vol if avg_vol > 0 else 1.0
        retest_vol_ratio = retest_vol / avg_vol if avg_vol > 0 else 1.0

        # Strong BoS volume is positive
        if bos_vol_ratio >= 1.5:
            bos_vol_score = 1.0
        elif bos_vol_ratio >= 1.0:
            bos_vol_score = 0.5 + (bos_vol_ratio - 1.0) * 0.5
        else:
            bos_vol_score = 0.3

        # Low retest volume is positive
        if retest_vol_ratio < 1.0:
            retest_vol_score = min(1.0, 0.7 + (1.0 - retest_vol_ratio) * 0.3)
        else:
            retest_vol_score = max(0.2, 0.7 - (retest_vol_ratio - 1.0) * 0.3)

        volume = min(1.0, (bos_vol_score + retest_vol_score) / 2.0)

        # -- Context alignment --
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        elif session in ("LONDON", "LONDON_US_OVERLAP"):
            ctx += 0.1
        if retest_vol_ratio < 1.0:
            ctx += 0.1
        # BoS is a trend-continuation play — best in TRENDING regime
        regime = context.get("regime", "")
        if regime == "TRENDING":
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

    def _level_confluence(
        self, price: float, levels: dict[str, float], atr: float
    ) -> float:
        """Score how many key levels are near the given price.

        Args:
            price: Price to check (the BoS broken swing level).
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

    def _find_target_above(
        self,
        entry: float,
        levels: dict[str, float],
        atr: float,
        risk: float,
        data: pd.DataFrame,
        tp2_candidate: float,
    ) -> float:
        """Find the nearest target above entry for a long trade.

        Prefers the TP2 swing projection, then key levels, then min_rr fallback.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (entry - stop).
            data: Full OHLCV DataFrame (for swing high lookback).
            tp2_candidate: Swing projection target (entry + prev_swing_size).

        Returns:
            Target price.
        """
        candidates: list[float] = []

        # TP2: swing projection
        if tp2_candidate > entry + 0.5 * atr:
            candidates.append(tp2_candidate)

        for key in ("pdh", "onh", "or_high"):
            val = levels.get(key)
            if val is not None and val > entry + 0.5 * atr:
                candidates.append(float(val))

        if "swing_high" in data.columns:
            recent_sh = data["swing_high"].iloc[-20:].dropna()
            if not recent_sh.empty:
                sh = float(recent_sh.iloc[-1])
                if sh > entry + 0.5 * atr:
                    candidates.append(sh)

        if candidates:
            nearest = min(candidates)
            if (nearest - entry) / risk >= self.min_rr:
                return nearest
        return entry + risk * self.min_rr

    def _find_target_below(
        self,
        entry: float,
        levels: dict[str, float],
        atr: float,
        risk: float,
        data: pd.DataFrame,
        tp2_candidate: float,
    ) -> float:
        """Find the nearest target below entry for a short trade.

        Prefers the TP2 swing projection, then key levels, then min_rr fallback.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (stop - entry).
            data: Full OHLCV DataFrame (for swing low lookback).
            tp2_candidate: Swing projection target (entry - prev_swing_size).

        Returns:
            Target price.
        """
        candidates: list[float] = []

        if tp2_candidate < entry - 0.5 * atr:
            candidates.append(tp2_candidate)

        for key in ("pdl", "onl", "or_low"):
            val = levels.get(key)
            if val is not None and val < entry - 0.5 * atr:
                candidates.append(float(val))

        if "swing_low" in data.columns:
            recent_sl = data["swing_low"].iloc[-20:].dropna()
            if not recent_sl.empty:
                sl = float(recent_sl.iloc[-1])
                if sl < entry - 0.5 * atr:
                    candidates.append(sl)

        if candidates:
            nearest = max(candidates)
            if (entry - nearest) / risk >= self.min_rr:
                return nearest
        return entry - risk * self.min_rr

    # ------------------------------------------------------------------
    # SQLite persistence
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Initialize SQLite database tables for BoS events."""
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except Exception:
            logger.debug("BoS: failed to init DB", exc_info=True)

    def _connect(self) -> sqlite3.Connection:
        """Open a WAL-mode SQLite connection.

        Returns:
            Open sqlite3.Connection with WAL journal mode enabled.
        """
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _log_bos_event(
        self,
        symbol: str,
        direction: str,
        break_price: float,
        break_time: str,
        swing_broken_price: float,
        previous_structure: str,
        retest_price: float,
        retest_time: str,
        consecutive_bos_count: int,
        timeframe: str = "5min",
    ) -> None:
        """Persist a detected BoS event to SQLite.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).
            direction: "BULLISH" or "BEARISH".
            break_price: The swing level that was broken.
            break_time: ISO timestamp of the BoS bar.
            swing_broken_price: Same as break_price (for schema clarity).
            previous_structure: Structure direction before/during the BoS.
            retest_price: Bar extreme price at the retest.
            retest_time: ISO timestamp of the retest bar.
            consecutive_bos_count: Number of consecutive BoS in this direction.
            timeframe: Chart timeframe string.
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO bos_events
                        (symbol, timeframe, direction, break_price, break_time,
                         swing_broken_price, previous_structure,
                         retest_price, retest_time,
                         consecutive_bos_count, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        symbol,
                        timeframe,
                        direction,
                        break_price,
                        break_time,
                        swing_broken_price,
                        previous_structure,
                        retest_price,
                        retest_time,
                        consecutive_bos_count,
                        "TRIGGERED",
                    ),
                )
        except Exception:
            logger.debug("BoS: failed to log bos event", exc_info=True)
