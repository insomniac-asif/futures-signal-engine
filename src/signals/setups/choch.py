"""Change of Character (CHoCH) setup detector.

STATUS: CALIBRATING (2026-03-19)
No backtest data yet. Pending first run to populate tier_lookup.

ICT concept: CHoCH marks the FIRST break of structure COUNTER to the prevailing
trend — i.e., the moment price transitions from one trend direction to the other.
This is distinct from BoS (Break of Structure), which confirms a continuation.

Detection logic:
1. Track the prevailing structure via swing highs and lows.
   - Bullish structure: sequence of Higher Highs (HH) + Higher Lows (HL)
   - Bearish structure: sequence of Lower Highs (LH) + Lower Lows (LL)
2. CHoCH event — counter-trend break:
   - Bullish CHoCH: in BEARISH structure, price closes ABOVE the most recent
     Lower High → structure has flipped from bearish to bullish.
   - Bearish CHoCH: in BULLISH structure, price closes BELOW the most recent
     Higher Low → structure has flipped from bullish to bearish.
3. After CHoCH, wait for a pullback that RETESTS the broken level:
   - Bullish: low touches within proximity_atr of the broken LH level AND
     closes above it (flipped support).
   - Bearish: high touches within proximity_atr of the broken HL level AND
     closes below it (flipped resistance).
4. One signal per CHoCH level (dedup via `_triggered_levels` set).
5. Stop: beyond the swing that originally defined the CHoCH + ATR*stop_buffer_atr.
6. TP1=1R, TP2=swing that initiated the old trend, TP3=measured move from the
   swing that started the old trend.

Scoring boosters:
- FVG overlapping retest zone → pattern_quality = 0.9+
- Key level (PDH/PDL/ONH/ONL) near CHoCH level → level_confluence boost
- LOW volume on retest (healthy pullback, not distribution) → volume/context boost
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
CREATE TABLE IF NOT EXISTS choch_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL DEFAULT '5min',
    direction TEXT NOT NULL,
    break_price REAL NOT NULL,
    break_time TEXT NOT NULL,
    swing_high_price REAL,
    swing_low_price REAL,
    previous_structure TEXT NOT NULL,
    retest_price REAL,
    retest_time TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING'
);
"""

_BULLISH = "BULLISH"
_BEARISH = "BEARISH"


class CHoCHSetup(Setup):
    """Change of Character (CHoCH) retest entry detector.

    Detects the FIRST counter-trend structure break (CHoCH) and waits for
    price to retest the broken level before entering in the new direction.
    Only one signal is emitted per CHoCH level to prevent double-triggering.
    """

    def __init__(
        self,
        retest_proximity_atr: float = 0.5,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        max_choch_age_bars: int = 50,
        swing_lookback: int = 5,
        db_path: str | None = None,
    ) -> None:
        """Initialize CHoCH setup.

        Args:
            retest_proximity_atr: How close bar must come to the CHoCH level
                (in ATR units) to qualify as a retest.
            stop_buffer_atr: Extra ATR buffer added to stop beyond swing extreme.
            min_rr: Minimum risk:reward ratio to emit a signal.
            max_choch_age_bars: Maximum bars to look back for a CHoCH event.
            swing_lookback: Bars on each side required to confirm a swing point.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to the project root.
        """
        self.retest_proximity_atr = retest_proximity_atr
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_choch_age_bars = max_choch_age_bars
        self.swing_lookback = swing_lookback

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

        # Track which CHoCH price levels have already fired a signal this session
        self._triggered_levels: set[float] = set()

    @property
    def name(self) -> SetupType:
        """The setup type identifier."""
        return SetupType.CHOCH

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for CHoCH retest entries.

        Args:
            data: OHLCV DataFrame with indicator columns already computed.
                Required: open, high, low, close, volume, atr.
                Optional (used for scoring): structure_shift (bool),
                structure_direction (str), last_choch_price (float),
                swing_high (float), swing_low (float),
                fvg_in_bullish_zone, fvg_in_bearish_zone.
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
            data, max(0, len(data) - self.max_choch_age_bars)
        )
        lookback = data.iloc[lookback_start:]

        if len(lookback) < self.swing_lookback * 2 + 3:
            return []

        # Use pre-computed columns if available; otherwise derive locally
        choch_events = self._find_choch_events(data, lookback)
        if not choch_events:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        for event in choch_events:
            if signals:
                break

            choch_price: float = event["break_price"]
            choch_ts: Any = event["break_time"]
            new_direction: str = event["new_direction"]
            swing_extreme: float = event["swing_extreme"]  # for stop placement
            previous_structure: str = event["previous_structure"]
            sw_high: float | None = event.get("swing_high_price")
            sw_low: float | None = event.get("swing_low_price")

            # Skip if this level already triggered
            if choch_price in self._triggered_levels:
                continue

            # Only scan bars AFTER the CHoCH event
            try:
                choch_loc = lookback.index.get_loc(choch_ts)
            except KeyError:
                continue
            post_choch = lookback.iloc[choch_loc + 1:]
            if post_choch.empty:
                continue

            for j in range(len(post_choch)):
                if signals:
                    break
                bar = post_choch.iloc[j]
                ts = post_choch.index[j]

                atr_val = bar.get("atr", 0)
                if pd.isna(atr_val) or atr_val <= 0:
                    continue

                proximity = self.retest_proximity_atr * atr_val

                if new_direction == _BULLISH:
                    sig = self._check_bullish_retest(
                        bar=bar,
                        ts=ts,
                        choch_price=choch_price,
                        choch_ts=choch_ts,
                        swing_extreme=swing_extreme,
                        sw_high=sw_high,
                        sw_low=sw_low,
                        previous_structure=previous_structure,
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
                        choch_price=choch_price,
                        choch_ts=choch_ts,
                        swing_extreme=swing_extreme,
                        sw_high=sw_high,
                        sw_low=sw_low,
                        previous_structure=previous_structure,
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
            "max_choch_age_bars": self.max_choch_age_bars,
            "swing_lookback": self.swing_lookback,
        }

    # ------------------------------------------------------------------
    # CHoCH event detection
    # ------------------------------------------------------------------

    def _find_choch_events(
        self,
        full_data: pd.DataFrame,
        lookback: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Identify CHoCH events in the lookback window.

        Uses pre-computed structure columns when available, otherwise derives
        swing highs/lows and structure locally.

        Args:
            full_data: Complete OHLCV DataFrame (for swing point columns).
            lookback: Session-clamped lookback slice.

        Returns:
            List of event dicts with keys: break_price, break_time,
            new_direction, swing_extreme, previous_structure,
            swing_high_price, swing_low_price.
        """
        events: list[dict[str, Any]] = []

        # ── Path 1: use pre-computed structure_shift column ──────────────
        if "structure_shift" in lookback.columns and "last_choch_price" in lookback.columns:
            shift_mask = lookback["structure_shift"].astype(bool)
            if shift_mask.any():
                indices = np.where(shift_mask.values)[0]
                # Take the most recent CHoCH bar
                choch_iloc = int(indices[-1])
                choch_bar = lookback.iloc[choch_iloc]
                choch_price = choch_bar.get("last_choch_price", None)
                if choch_price is not None and not pd.isna(choch_price) and choch_price > 0:
                    new_dir = str(choch_bar.get("structure_direction", _BULLISH))
                    prev_dir = _BEARISH if new_dir == _BULLISH else _BULLISH
                    # Safe swing lookups — guard against empty series after dropna
                    def _safe_last(series, col, end_idx):
                        if col not in series.columns:
                            return None
                        vals = series[col].iloc[:end_idx + 1].dropna()
                        return float(vals.iloc[-1]) if len(vals) > 0 else None

                    if new_dir == _BULLISH:
                        swing_extreme = _safe_last(lookback, "swing_low", choch_iloc) or choch_bar["low"]
                    else:
                        swing_extreme = _safe_last(lookback, "swing_high", choch_iloc) or choch_bar["high"]

                    sw_high = _safe_last(lookback, "swing_high", choch_iloc)
                    sw_low = _safe_last(lookback, "swing_low", choch_iloc)
                    events.append({
                        "break_price": float(choch_price),
                        "break_time": lookback.index[choch_iloc],
                        "new_direction": new_dir,
                        "swing_extreme": swing_extreme,
                        "previous_structure": prev_dir,
                        "swing_high_price": sw_high,
                        "swing_low_price": sw_low,
                    })
                    return events

        # ── Path 2: derive swing structure locally ───────────────────────
        events = self._derive_choch_locally(lookback)
        return events

    def _derive_choch_locally(
        self, lookback: pd.DataFrame
    ) -> list[dict[str, Any]]:
        """Derive CHoCH events purely from OHLCV data.

        Computes local swing highs and lows (pivot points), then walks through
        them to identify when price makes the FIRST counter-trend structure break.

        Args:
            lookback: Session-clamped OHLCV slice.

        Returns:
            List of event dicts (most recent first).
        """
        n = self.swing_lookback
        highs = lookback["high"].values
        lows = lookback["low"].values
        closes = lookback["close"].values

        # Identify swing highs and lows using a simple pivot approach
        swing_highs: list[tuple[int, float]] = []  # (iloc, price)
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

        # Walk through swing highs to find bearish CHoCH:
        # In a BULLISH structure (HH + HL), a close below the last Higher Low
        # is a bearish CHoCH. We scan recent bars (after the last swing low)
        # for such a close.
        # Conversely, walk swing lows to find bullish CHoCH.

        # Try bullish CHoCH first: in bearish structure, close above last LH
        # Bearish structure requires: last two swing highs form LH (sh[-1] < sh[-2])
        if swing_highs[-1][1] < swing_highs[-2][1]:
            # Confirmed bearish structure — look for close above the last Lower High
            lh_iloc, lh_price = swing_highs[-1]
            # Scan bars AFTER the LH for a CHoCH close above it
            for i in range(lh_iloc + 1, len(lookback)):
                if closes[i] > lh_price:
                    choch_ts = lookback.index[i]
                    # Stop reference: most recent swing low before the CHoCH
                    sl_candidates = [sl for sl in swing_lows if sl[0] < i]
                    swing_extreme = sl_candidates[-1][1] if sl_candidates else float(lows[i])
                    sw_low_price = swing_extreme
                    sh_candidates = [sh for sh in swing_highs if sh[0] < i]
                    sw_high_price = sh_candidates[-1][1] if sh_candidates else None
                    events.append({
                        "break_price": lh_price,
                        "break_time": choch_ts,
                        "new_direction": _BULLISH,
                        "swing_extreme": swing_extreme,
                        "previous_structure": _BEARISH,
                        "swing_high_price": sw_high_price,
                        "swing_low_price": sw_low_price,
                    })
                    break  # Only the first CHoCH bar

        # Try bearish CHoCH: in bullish structure, close below last HL
        if swing_lows[-1][1] > swing_lows[-2][1]:
            # Confirmed bullish structure — look for close below the last Higher Low
            hl_iloc, hl_price = swing_lows[-1]
            for i in range(hl_iloc + 1, len(lookback)):
                if closes[i] < hl_price:
                    choch_ts = lookback.index[i]
                    sh_candidates = [sh for sh in swing_highs if sh[0] < i]
                    swing_extreme = sh_candidates[-1][1] if sh_candidates else float(highs[i])
                    sw_high_price = swing_extreme
                    sl_candidates = [sl for sl in swing_lows if sl[0] < i]
                    sw_low_price = sl_candidates[-1][1] if sl_candidates else None
                    events.append({
                        "break_price": hl_price,
                        "break_time": choch_ts,
                        "new_direction": _BEARISH,
                        "swing_extreme": swing_extreme,
                        "previous_structure": _BULLISH,
                        "swing_high_price": sw_high_price,
                        "swing_low_price": sw_low_price,
                    })
                    break

        # Return most recently detected event first
        if events:
            events.sort(key=lambda e: e["break_time"], reverse=True)
        return events

    # ------------------------------------------------------------------
    # Retest checkers
    # ------------------------------------------------------------------

    def _check_bullish_retest(
        self,
        bar: pd.Series,
        ts: Any,
        choch_price: float,
        choch_ts: Any,
        swing_extreme: float,
        sw_high: float | None,
        sw_low: float | None,
        previous_structure: str,
        proximity: float,
        atr_val: float,
        data: pd.DataFrame,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Check whether this bar is a valid bullish CHoCH retest entry.

        Conditions:
        - Bar's low touches within proximity of choch_price (pullback toward LH).
        - Bar's close > choch_price (level held as new support).

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of the current bar.
            choch_price: The broken Lower High now acting as support.
            choch_ts: Timestamp of the CHoCH bar (for logging).
            swing_extreme: The swing low below CHoCH (for stop placement).
            sw_high: Most recent swing high (for target lookup).
            sw_low: Most recent swing low (for stop fallback).
            previous_structure: The prior trend direction ("BEARISH").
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
        low_touch = bar["low"] <= choch_price + proximity
        close_above = bar["close"] > choch_price
        if not (low_touch and close_above):
            return None

        entry = float(bar["close"])

        # Stop: below the swing extreme (the LL that defined the old bearish trend)
        stop = swing_extreme - self.stop_buffer_atr * atr_val
        risk = entry - stop
        if risk <= 0:
            return None

        # Targets:
        # TP1 = 1R (handled by compute_tp_levels on Signal)
        # TP2 = swing that started the old trend (prior swing high before CHoCH)
        # TP3 = measured move (CHoCH range projected from break)
        target = self._find_target_above(entry, levels, atr_val, risk, data)
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = bar["low"] <= choch_price + 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bullish_zone", False))

        scores = self._score(
            retest_price=float(bar["low"]),
            choch_price=choch_price,
            atr_val=atr_val,
            rr=rr,
            bar_volume=float(bar["volume"]),
            avg_vol=float(avg_vol),
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            direction=_BULLISH,
            levels=levels,
            context=context,
        )

        self._triggered_levels.add(choch_price)
        self._log_choch_event(
            symbol=instrument,
            direction=_BULLISH,
            break_price=choch_price,
            break_time=str(choch_ts),
            sw_high=sw_high,
            sw_low=sw_low,
            previous_structure=previous_structure,
            retest_price=float(bar["low"]),
            retest_time=str(ts),
        )

        notes = (
            f"CHoCH bullish — bearish structure broken: Lower High at {choch_price:.2f} "
            f"now acting as support. "
            f"Bar low {bar['low']:.2f} pulled back within {abs(bar['low'] - choch_price):.2f} pts, "
            f"closed at {entry:.2f} (held support). "
            f"Stop {stop:.2f} (below swing extreme {swing_extreme:.2f}) → "
            f"Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG at retest: {has_fvg}. Tight retest: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        sig = Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.CHOCH,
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
        choch_price: float,
        choch_ts: Any,
        swing_extreme: float,
        sw_high: float | None,
        sw_low: float | None,
        previous_structure: str,
        proximity: float,
        atr_val: float,
        data: pd.DataFrame,
        rolling_avg_vol: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Check whether this bar is a valid bearish CHoCH retest entry.

        Conditions:
        - Bar's high touches within proximity of choch_price (rally toward HL).
        - Bar's close < choch_price (level held as new resistance).

        Args:
            bar: Current OHLCV bar.
            ts: Timestamp of the current bar.
            choch_price: The broken Higher Low now acting as resistance.
            choch_ts: Timestamp of the CHoCH bar (for logging).
            swing_extreme: The swing high above CHoCH (for stop placement).
            sw_high: Most recent swing high (for stop fallback).
            sw_low: Most recent swing low (for target lookup).
            previous_structure: The prior trend direction ("BULLISH").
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
        high_touch = bar["high"] >= choch_price - proximity
        close_below = bar["close"] < choch_price
        if not (high_touch and close_below):
            return None

        entry = float(bar["close"])

        # Stop: above the swing extreme (the HH that defined the old bullish trend)
        stop = swing_extreme + self.stop_buffer_atr * atr_val
        risk = stop - entry
        if risk <= 0:
            return None

        target = self._find_target_below(entry, levels, atr_val, risk, data)
        rr = (entry - target) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        tight_retest = bar["high"] >= choch_price - 0.3 * atr_val
        has_fvg = bool(bar.get("fvg_in_bearish_zone", False))

        scores = self._score(
            retest_price=float(bar["high"]),
            choch_price=choch_price,
            atr_val=atr_val,
            rr=rr,
            bar_volume=float(bar["volume"]),
            avg_vol=float(avg_vol),
            tight_retest=tight_retest,
            has_fvg=has_fvg,
            direction=_BEARISH,
            levels=levels,
            context=context,
        )

        self._triggered_levels.add(choch_price)
        self._log_choch_event(
            symbol=instrument,
            direction=_BEARISH,
            break_price=choch_price,
            break_time=str(choch_ts),
            sw_high=sw_high,
            sw_low=sw_low,
            previous_structure=previous_structure,
            retest_price=float(bar["high"]),
            retest_time=str(ts),
        )

        notes = (
            f"CHoCH bearish — bullish structure broken: Higher Low at {choch_price:.2f} "
            f"now acting as resistance. "
            f"Bar high {bar['high']:.2f} pulled back within {abs(bar['high'] - choch_price):.2f} pts, "
            f"closed at {entry:.2f} (held resistance). "
            f"Stop {stop:.2f} (above swing extreme {swing_extreme:.2f}) → "
            f"Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG at retest: {has_fvg}. Tight retest: {tight_retest}. "
            f"Regime: {context.get('regime', 'N/A')}"
        )

        sig = Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.CHOCH,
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
        """Compute six-dimension score breakdown for a CHoCH signal.

        Args:
            retest_price: Bar's extreme that touched the CHoCH level
                (low for bullish, high for bearish).
            choch_price: The CHoCH level price (broken LH or HL).
            atr_val: Current ATR value.
            rr: Risk:reward ratio.
            bar_volume: Volume on the retest bar.
            avg_vol: Rolling 20-bar average volume.
            tight_retest: Whether the retest came within 0.3 ATR.
            has_fvg: Whether an FVG exists at the retest zone.
            direction: "BULLISH" or "BEARISH".
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Dict with six scoring dimensions, each 0.0–1.0.
        """
        # -- Pattern quality --
        # Base 0.65; FVG confluence at retest is the strongest boost.
        # Tight retest (close to level) adds incremental quality.
        pattern = 0.65
        if has_fvg:
            pattern = 0.9
        elif tight_retest:
            pattern = min(1.0, pattern + 0.15)
        pattern = min(1.0, pattern)

        # -- Level confluence --
        confluence = self._level_confluence(choch_price, levels, atr_val)

        # -- Volume confirmation --
        # On a retest, LOW volume = healthy pullback (no distribution).
        # HIGH volume on retest may indicate failure / continued momentum against us.
        vol_ratio = bar_volume / avg_vol if avg_vol > 0 else 1.0
        if vol_ratio < 1.0:
            volume = min(1.0, 0.7 + (1.0 - vol_ratio) * 0.3)
        else:
            volume = max(0.2, 0.7 - (vol_ratio - 1.0) * 0.3)
        volume = min(1.0, volume)

        # -- Context alignment --
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        elif session in ("LONDON", "LONDON_US_OVERLAP"):
            ctx += 0.1
        if vol_ratio < 1.0:
            ctx += 0.1
        # CHoCH is a reversal; it performs best after a clean trending move
        regime = context.get("regime", "")
        if regime == "TRENDING":
            ctx += 0.05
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

    def _find_target_above(
        self,
        entry: float,
        levels: dict[str, float],
        atr: float,
        risk: float,
        data: pd.DataFrame,
    ) -> float:
        """Find the nearest target level above entry for a long trade.

        Checks key levels and recent swing highs, then falls back to min_rr.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (entry - stop).
            data: Full OHLCV DataFrame (for swing high lookback).

        Returns:
            Target price.
        """
        candidates: list[float] = []
        for key in ("pdh", "onh", "or_high", "vwap"):
            val = levels.get(key)
            if val is not None and val > entry + 0.5 * atr:
                candidates.append(float(val))

        # Recent swing high as measured-move target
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
    ) -> float:
        """Find the nearest target level below entry for a short trade.

        Checks key levels and recent swing lows, then falls back to min_rr.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (stop - entry).
            data: Full OHLCV DataFrame (for swing low lookback).

        Returns:
            Target price.
        """
        candidates: list[float] = []
        for key in ("pdl", "onl", "or_low", "vwap"):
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
        """Initialize SQLite database tables for CHoCH events."""
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except Exception:
            logger.debug("CHoCH: failed to init DB", exc_info=True)

    def _connect(self) -> sqlite3.Connection:
        """Open a WAL-mode SQLite connection.

        Returns:
            Open sqlite3.Connection with WAL journal mode enabled.
        """
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _log_choch_event(
        self,
        symbol: str,
        direction: str,
        break_price: float,
        break_time: str,
        sw_high: float | None,
        sw_low: float | None,
        previous_structure: str,
        retest_price: float,
        retest_time: str,
        timeframe: str = "5min",
    ) -> None:
        """Persist a detected CHoCH event to SQLite.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).
            direction: "BULLISH" or "BEARISH".
            break_price: The CHoCH break level (broken LH or HL).
            break_time: ISO timestamp of the CHoCH bar.
            sw_high: Swing high price at time of CHoCH (or None).
            sw_low: Swing low price at time of CHoCH (or None).
            previous_structure: Structure before the CHoCH.
            retest_price: Bar extreme price at the retest.
            retest_time: ISO timestamp of the retest bar.
            timeframe: Chart timeframe string.
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO choch_events
                        (symbol, timeframe, direction, break_price, break_time,
                         swing_high_price, swing_low_price, previous_structure,
                         retest_price, retest_time, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        symbol,
                        timeframe,
                        direction,
                        break_price,
                        break_time,
                        sw_high,
                        sw_low,
                        previous_structure,
                        retest_price,
                        retest_time,
                        "TRIGGERED",
                    ),
                )
        except Exception:
            logger.debug("CHoCH: failed to log choch event", exc_info=True)
