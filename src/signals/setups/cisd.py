"""Change In State Of Delivery (CISD) setup detector.

ICT concept: tracks the "delivery state" of each candle (bullish, bearish, or neutral)
and fires when the state changes. The candle that causes the state change becomes a
reference level — its body is retested for entry in the new delivery direction.

Detection overview:
1. Classify each candle as bullish delivery, bearish delivery, or neutral.
   - Bullish delivery: close > open AND close > previous close
   - Bearish delivery: close < open AND close < previous close
   - Neutral: neither
2. CISD (Change In State Of Delivery) occurs when:
   - Bullish CISD: at least one prior bearish delivery candle exists and the
     current candle closes ABOVE the opening price of the last bearish delivery candle.
   - Bearish CISD: at least one prior bullish delivery candle exists and the
     current candle closes BELOW the opening price of the last bullish delivery candle.
3. After CISD, wait for price to retrace into the CISD candle's body.
   - LONG entry: price retraces to CISD body zone and closes above the body midpoint.
   - SHORT entry: price retraces to CISD body zone and closes below the body midpoint.
4. Stop beyond the CISD candle wick (+ ATR buffer). Target = preceding swing that
   was being "delivered to" before the state change, or nearest key level.

One signal per CISD event (tracked via `_triggered_cisd_times` set).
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
CREATE TABLE IF NOT EXISTS cisd_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL DEFAULT '5min',
    direction TEXT NOT NULL,
    cisd_candle_time TEXT NOT NULL,
    cisd_candle_open REAL NOT NULL,
    cisd_candle_close REAL NOT NULL,
    cisd_candle_high REAL NOT NULL,
    cisd_candle_low REAL NOT NULL,
    last_delivery_state TEXT NOT NULL,
    new_delivery_state TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING'
);
"""

# Delivery state constants
_BULLISH = "BULLISH"
_BEARISH = "BEARISH"
_NEUTRAL = "NEUTRAL"


class CISDSetup(Setup):
    """Change In State Of Delivery (CISD) retest entry detector.

    Identifies when the per-candle delivery state flips direction and waits
    for price to retrace into the CISD candle's body before entering in the
    new delivery direction. One signal is emitted per CISD event to prevent
    double-triggering.
    """

    def __init__(
        self,
        retest_proximity_atr: float = 0.3,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        max_cisd_age_bars: int = 40,
        db_path: str | None = None,
    ) -> None:
        """Initialize CISD setup.

        Args:
            retest_proximity_atr: How close price must come to the CISD body
                (in ATR units) to qualify as a retest.
            stop_buffer_atr: Extra ATR buffer added to stop beyond the CISD
                candle wick extreme.
            min_rr: Minimum risk:reward ratio required to emit a signal.
            max_cisd_age_bars: Maximum number of bars to search back for a
                recent CISD event.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to the project root.
        """
        self.retest_proximity_atr = retest_proximity_atr
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_cisd_age_bars = max_cisd_age_bars

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

        # Track which CISD candle timestamps have already fired a signal
        # so we don't double-trigger the same event.
        self._triggered_cisd_times: set[Any] = set()

    @property
    def name(self) -> SetupType:
        """The setup type identifier."""
        return SetupType.CISD

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for CISD retest entries.

        Args:
            data: OHLCV DataFrame with indicator columns already computed.
                Required columns: open, high, low, close, volume, atr.
                Optional (used for scoring): ema_9, ema_21, regime,
                fvg_in_bullish_zone, fvg_in_bearish_zone.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, etc.).
            context: Context dict. Must include 'instrument'. Optional keys:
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
        if len(data) < 5:
            return []

        # Classify delivery state for every bar vectorised
        delivery = self._classify_delivery(data)

        # Clamp lookback to today's session so we don't cross session boundaries
        lookback_start = clamp_scan_start_to_today(data, max(0, len(data) - self.max_cisd_age_bars))
        lookback = data.iloc[lookback_start:]
        delivery_lb = delivery.iloc[lookback_start:]

        if len(lookback) < 3:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        # Walk forward through the lookback window looking for CISD candles.
        # We stop as soon as we have one signal.
        for i in range(1, len(lookback) - 1):
            if signals:
                break

            cisd_ts = lookback.index[i]

            # Already signalled this CISD event?
            if cisd_ts in self._triggered_cisd_times:
                continue

            cisd_bar = lookback.iloc[i]
            cisd_state = delivery_lb.iloc[i]
            prev_state = delivery_lb.iloc[i - 1]

            # -----------------------------------------------------------------
            # Step 1: Detect the CISD moment
            # -----------------------------------------------------------------
            # Find the last bearish/bullish delivery candle before index i in
            # the lookback window.
            last_bearish_open, last_bullish_open = self._last_delivery_opens(
                lookback, delivery_lb, i
            )

            cisd_direction: str | None = None
            prior_delivery_state: str | None = None

            # Bullish CISD: must be coming out of bearish delivery,
            # and this candle closes above the last bearish candle's open.
            if (
                last_bearish_open is not None
                and cisd_bar["close"] > last_bearish_open
                and prev_state in (_BEARISH, _NEUTRAL)
            ):
                cisd_direction = _BULLISH
                prior_delivery_state = _BEARISH

            # Bearish CISD: must be coming out of bullish delivery,
            # and this candle closes below the last bullish candle's open.
            elif (
                last_bullish_open is not None
                and cisd_bar["close"] < last_bullish_open
                and prev_state in (_BULLISH, _NEUTRAL)
            ):
                cisd_direction = _BEARISH
                prior_delivery_state = _BULLISH

            if cisd_direction is None:
                continue

            # -----------------------------------------------------------------
            # Step 2: Scan bars AFTER the CISD candle for a retest
            # -----------------------------------------------------------------
            post_cisd = lookback.iloc[i + 1:]
            if post_cisd.empty:
                continue

            cisd_open = float(cisd_bar["open"])
            cisd_close = float(cisd_bar["close"])
            cisd_high = float(cisd_bar["high"])
            cisd_low = float(cisd_bar["low"])

            body_top = max(cisd_open, cisd_close)
            body_bot = min(cisd_open, cisd_close)
            body_mid = (body_top + body_bot) / 2.0

            for j in range(len(post_cisd)):
                if signals:
                    break

                bar = post_cisd.iloc[j]
                ts = post_cisd.index[j]

                atr_val = bar.get("atr", 0)
                if pd.isna(atr_val) or atr_val <= 0:
                    continue

                proximity = self.retest_proximity_atr * atr_val

                if cisd_direction == _BULLISH:
                    sig = self._check_bullish_entry(
                        bar=bar,
                        ts=ts,
                        cisd_ts=cisd_ts,
                        body_top=body_top,
                        body_bot=body_bot,
                        body_mid=body_mid,
                        cisd_low=cisd_low,
                        atr_val=atr_val,
                        proximity=proximity,
                        rolling_avg_vol=rolling_avg_vol,
                        cisd_bar=cisd_bar,
                        prior_delivery_state=prior_delivery_state,
                        data=data,
                        levels=levels,
                        context=context,
                        instrument=instrument,
                    )
                    if sig:
                        signals.append(sig)
                else:
                    sig = self._check_bearish_entry(
                        bar=bar,
                        ts=ts,
                        cisd_ts=cisd_ts,
                        body_top=body_top,
                        body_bot=body_bot,
                        body_mid=body_mid,
                        cisd_high=cisd_high,
                        atr_val=atr_val,
                        proximity=proximity,
                        rolling_avg_vol=rolling_avg_vol,
                        cisd_bar=cisd_bar,
                        prior_delivery_state=prior_delivery_state,
                        data=data,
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
            "max_cisd_age_bars": self.max_cisd_age_bars,
        }

    # ------------------------------------------------------------------
    # Entry checkers
    # ------------------------------------------------------------------

    def _check_bullish_entry(
        self,
        bar: pd.Series,
        ts: Any,
        cisd_ts: Any,
        body_top: float,
        body_bot: float,
        body_mid: float,
        cisd_low: float,
        atr_val: float,
        proximity: float,
        rolling_avg_vol: pd.Series,
        cisd_bar: pd.Series,
        prior_delivery_state: str | None,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Check whether this bar is a valid bullish CISD retest entry.

        Entry conditions:
        - Bar's low retraces into or near the CISD body zone (within proximity).
        - Bar closes above the body midpoint (buyers defending the zone).

        Args:
            bar: Current OHLCV bar being evaluated.
            ts: Timestamp of the current bar.
            cisd_ts: Timestamp of the CISD candle (for dedup tracking).
            body_top: Upper edge of CISD candle body.
            body_bot: Lower edge of CISD candle body.
            body_mid: Midpoint of CISD candle body.
            cisd_low: Low of the CISD candle (wick, used for stop placement).
            atr_val: ATR value at the current bar.
            proximity: ATR-based proximity threshold for the body zone.
            rolling_avg_vol: Pre-computed rolling average volume series.
            cisd_bar: The original CISD candle (for scoring body ratio).
            prior_delivery_state: Delivery state before the CISD ("BEARISH" etc.).
            data: Full OHLCV DataFrame for swing-point lookups.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.

        Returns:
            Signal if all conditions are met, else None.
        """
        # Price must retrace into or near the CISD body
        low_in_zone = bar["low"] <= body_top + proximity
        close_above_mid = bar["close"] > body_mid
        if not (low_in_zone and close_above_mid):
            return None

        entry = float(bar["close"])
        stop = cisd_low - self.stop_buffer_atr * atr_val
        risk = entry - stop
        if risk <= 0:
            return None

        target = self._find_target_above(entry, levels, atr_val, risk, data)
        rr = (target - entry) / risk
        if rr < self.min_rr:
            return None

        avg_vol = rolling_avg_vol.get(ts, bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = bar["volume"]

        cisd_vol = float(cisd_bar["volume"])
        cisd_body_ratio = self._body_ratio(cisd_bar)
        has_fvg = bool(bar.get("fvg_in_bullish_zone", False))

        scores = self._score(
            cisd_bar=cisd_bar,
            retest_bar=bar,
            cisd_body_ratio=cisd_body_ratio,
            cisd_vol=cisd_vol,
            retest_vol=float(bar["volume"]),
            avg_vol=float(avg_vol),
            rr=rr,
            direction=_BULLISH,
            has_fvg=has_fvg,
            body_top=body_top,
            body_bot=body_bot,
            levels=levels,
            context=context,
            atr_val=atr_val,
        )

        self._triggered_cisd_times.add(cisd_ts)
        self._log_cisd_event(
            symbol=instrument,
            direction=_BULLISH,
            cisd_ts=str(cisd_ts),
            cisd_bar=cisd_bar,
            last_delivery_state=prior_delivery_state or _BEARISH,
            new_delivery_state=_BULLISH,
            status="TRIGGERED",
        )

        body_range = body_top - body_bot
        notes = (
            f"CISD bullish — delivery flipped from {prior_delivery_state} to BULLISH. "
            f"CISD candle at {cisd_ts}: open={cisd_bar['open']:.2f} close={cisd_bar['close']:.2f} "
            f"body ratio={cisd_body_ratio:.0%}. "
            f"Retest bar low {bar['low']:.2f} entered body zone "
            f"[{body_bot:.2f}–{body_top:.2f}], closed at {entry:.2f} (above mid {body_mid:.2f}). "
            f"Stop {stop:.2f} (below CISD wick {cisd_low:.2f}) → Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG at retest: {has_fvg}. Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.CISD,
            direction=Direction.LONG,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _check_bearish_entry(
        self,
        bar: pd.Series,
        ts: Any,
        cisd_ts: Any,
        body_top: float,
        body_bot: float,
        body_mid: float,
        cisd_high: float,
        atr_val: float,
        proximity: float,
        rolling_avg_vol: pd.Series,
        cisd_bar: pd.Series,
        prior_delivery_state: str | None,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Check whether this bar is a valid bearish CISD retest entry.

        Entry conditions:
        - Bar's high retraces into or near the CISD body zone (within proximity).
        - Bar closes below the body midpoint (sellers defending the zone).

        Args:
            bar: Current OHLCV bar being evaluated.
            ts: Timestamp of the current bar.
            cisd_ts: Timestamp of the CISD candle (for dedup tracking).
            body_top: Upper edge of CISD candle body.
            body_bot: Lower edge of CISD candle body.
            body_mid: Midpoint of CISD candle body.
            cisd_high: High of the CISD candle (wick, used for stop placement).
            atr_val: ATR value at the current bar.
            proximity: ATR-based proximity threshold for the body zone.
            rolling_avg_vol: Pre-computed rolling average volume series.
            cisd_bar: The original CISD candle (for scoring body ratio).
            prior_delivery_state: Delivery state before the CISD ("BULLISH" etc.).
            data: Full OHLCV DataFrame for swing-point lookups.
            levels: Key levels dict.
            context: Context dict.
            instrument: Instrument symbol string.

        Returns:
            Signal if all conditions are met, else None.
        """
        # Price must retrace into or near the CISD body
        high_in_zone = bar["high"] >= body_bot - proximity
        close_below_mid = bar["close"] < body_mid
        if not (high_in_zone and close_below_mid):
            return None

        entry = float(bar["close"])
        stop = cisd_high + self.stop_buffer_atr * atr_val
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

        cisd_vol = float(cisd_bar["volume"])
        cisd_body_ratio = self._body_ratio(cisd_bar)
        has_fvg = bool(bar.get("fvg_in_bearish_zone", False))

        scores = self._score(
            cisd_bar=cisd_bar,
            retest_bar=bar,
            cisd_body_ratio=cisd_body_ratio,
            cisd_vol=cisd_vol,
            retest_vol=float(bar["volume"]),
            avg_vol=float(avg_vol),
            rr=rr,
            direction=_BEARISH,
            has_fvg=has_fvg,
            body_top=body_top,
            body_bot=body_bot,
            levels=levels,
            context=context,
            atr_val=atr_val,
        )

        self._triggered_cisd_times.add(cisd_ts)
        self._log_cisd_event(
            symbol=instrument,
            direction=_BEARISH,
            cisd_ts=str(cisd_ts),
            cisd_bar=cisd_bar,
            last_delivery_state=prior_delivery_state or _BULLISH,
            new_delivery_state=_BEARISH,
            status="TRIGGERED",
        )

        notes = (
            f"CISD bearish — delivery flipped from {prior_delivery_state} to BEARISH. "
            f"CISD candle at {cisd_ts}: open={cisd_bar['open']:.2f} close={cisd_bar['close']:.2f} "
            f"body ratio={cisd_body_ratio:.0%}. "
            f"Retest bar high {bar['high']:.2f} entered body zone "
            f"[{body_bot:.2f}–{body_top:.2f}], closed at {entry:.2f} (below mid {body_mid:.2f}). "
            f"Stop {stop:.2f} (above CISD wick {cisd_high:.2f}) → Target {target:.2f} (R:R {rr:.1f}). "
            f"FVG at retest: {has_fvg}. Regime: {context.get('regime', 'N/A')}"
        )

        return Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.CISD,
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
        cisd_bar: pd.Series,
        retest_bar: pd.Series,
        cisd_body_ratio: float,
        cisd_vol: float,
        retest_vol: float,
        avg_vol: float,
        rr: float,
        direction: str,
        has_fvg: bool,
        body_top: float,
        body_bot: float,
        levels: dict[str, float],
        context: dict[str, Any],
        atr_val: float,
    ) -> dict[str, float]:
        """Compute six-dimension score breakdown for a CISD signal.

        Args:
            cisd_bar: The CISD candle (delivery state change bar).
            retest_bar: The retest entry bar.
            cisd_body_ratio: Body-to-range ratio of the CISD candle (0–1).
            cisd_vol: Volume on the CISD candle.
            retest_vol: Volume on the retest bar.
            avg_vol: Rolling 20-bar average volume.
            rr: Risk:reward ratio of the trade.
            direction: "BULLISH" or "BEARISH".
            has_fvg: Whether an FVG exists at the retest zone.
            body_top: Upper edge of CISD body.
            body_bot: Lower edge of CISD body.
            levels: Key levels dict.
            context: Context dict.
            atr_val: Current ATR value.

        Returns:
            Dict with six scoring dimensions, each 0.0–1.0.
        """
        # -- Pattern quality --
        # Base 0.6; +0.2 for clean CISD body (>60% body/range ratio); +0.1 for FVG at retest
        pattern = 0.6
        if cisd_body_ratio >= 0.6:
            pattern += 0.2
        if has_fvg:
            pattern += 0.1
        pattern = min(1.0, pattern)

        # -- Level confluence --
        body_centre = (body_top + body_bot) / 2.0
        confluence = self._level_confluence(body_centre, levels, atr_val)

        # -- Volume confirmation --
        # CISD candle should have above-average volume (momentum / commitment).
        # Retest candle should have below-average volume (healthy pullback, not distribution).
        cisd_vol_ratio = cisd_vol / avg_vol if avg_vol > 0 else 1.0
        retest_vol_ratio = retest_vol / avg_vol if avg_vol > 0 else 1.0

        # Strong CISD candle volume is positive
        cisd_vol_score = min(1.0, 0.5 + (cisd_vol_ratio - 1.0) * 0.25) if cisd_vol_ratio >= 1.0 else 0.4
        # Low retest volume is positive (0.7 base, boosted if vol < avg)
        if retest_vol_ratio < 1.0:
            retest_vol_score = min(1.0, 0.7 + (1.0 - retest_vol_ratio) * 0.3)
        else:
            retest_vol_score = max(0.2, 0.7 - (retest_vol_ratio - 1.0) * 0.3)

        volume = min(1.0, (cisd_vol_score + retest_vol_score) / 2.0)

        # -- Context alignment --
        ctx = 0.5
        session = context.get("session", "")
        if session in ("NY_OPEN", "AFTERNOON"):
            ctx += 0.2
        elif session in ("LONDON", "LONDON_US_OVERLAP"):
            ctx += 0.1
        # Low-volume retest is a contextual confirmation
        if retest_vol_ratio < 1.0:
            ctx += 0.1
        # Regime check: CISD works in all regimes but is strongest in trending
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

    @staticmethod
    def _classify_delivery(data: pd.DataFrame) -> pd.Series:
        """Classify each bar's delivery state as BULLISH, BEARISH, or NEUTRAL.

        Vectorised implementation using shifted columns.

        Args:
            data: OHLCV DataFrame. Must have 'open', 'close' columns.

        Returns:
            pd.Series of str with same index as data, one of
            "BULLISH", "BEARISH", or "NEUTRAL".
        """
        prev_close = data["close"].shift(1)
        bullish = (data["close"] > data["open"]) & (data["close"] > prev_close)
        bearish = (data["close"] < data["open"]) & (data["close"] < prev_close)

        state = pd.Series(_NEUTRAL, index=data.index, dtype=str)
        state = state.where(~bullish, _BULLISH)
        state = state.where(~bearish, _BEARISH)
        return state

    @staticmethod
    def _body_ratio(bar: pd.Series) -> float:
        """Compute the body-to-full-range ratio for a candle.

        Args:
            bar: OHLCV candle row.

        Returns:
            Float in [0, 1]. 1.0 = no wicks; 0.0 = all wick, no body.
        """
        full_range = float(bar["high"]) - float(bar["low"])
        if full_range <= 0:
            return 0.0
        body = abs(float(bar["close"]) - float(bar["open"]))
        return min(1.0, body / full_range)

    @staticmethod
    def _last_delivery_opens(
        lookback: pd.DataFrame,
        delivery: pd.Series,
        current_idx: int,
    ) -> tuple[float | None, float | None]:
        """Find the opening price of the most recent bearish and bullish delivery candle
        before the current index within the lookback window.

        Args:
            lookback: The sliced lookback DataFrame (aligned to delivery series).
            delivery: Delivery state Series aligned to lookback.
            current_idx: The integer position within lookback up to which we search.

        Returns:
            Tuple of (last_bearish_open, last_bullish_open). Either may be None
            if no such candle was found in the preceding bars.
        """
        last_bearish_open: float | None = None
        last_bullish_open: float | None = None

        for k in range(current_idx - 1, -1, -1):
            state = delivery.iloc[k]
            o = float(lookback.iloc[k]["open"])
            if last_bearish_open is None and state == _BEARISH:
                last_bearish_open = o
            if last_bullish_open is None and state == _BULLISH:
                last_bullish_open = o
            if last_bearish_open is not None and last_bullish_open is not None:
                break

        return last_bearish_open, last_bullish_open

    def _level_confluence(
        self, price: float, levels: dict[str, float], atr: float
    ) -> float:
        """Score how many key levels are near the given price.

        Args:
            price: Price to check (the CISD body centre).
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

        Checks key levels first, then falls back to min_rr multiple of risk.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (entry - stop).
            data: Full OHLCV DataFrame (used for swing high lookback).

        Returns:
            Target price.
        """
        candidates: list[float] = []
        for key in ("pdh", "onh", "or_high", "vwap"):
            val = levels.get(key)
            if val is not None and val > entry + 0.5 * atr:
                candidates.append(float(val))

        # Also consider recent swing highs as targets
        swing_high = self._find_recent_swing_high(data)
        if swing_high is not None and swing_high > entry + 0.5 * atr:
            candidates.append(swing_high)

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

        Checks key levels first, then falls back to min_rr multiple of risk.

        Args:
            entry: Entry price.
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points (stop - entry).
            data: Full OHLCV DataFrame (used for swing low lookback).

        Returns:
            Target price.
        """
        candidates: list[float] = []
        for key in ("pdl", "onl", "or_low", "vwap"):
            val = levels.get(key)
            if val is not None and val < entry - 0.5 * atr:
                candidates.append(float(val))

        swing_low = self._find_recent_swing_low(data)
        if swing_low is not None and swing_low < entry - 0.5 * atr:
            candidates.append(swing_low)

        if candidates:
            nearest = max(candidates)
            if (entry - nearest) / risk >= self.min_rr:
                return nearest
        return entry - risk * self.min_rr

    @staticmethod
    def _find_recent_swing_high(
        data: pd.DataFrame, lookback: int = 20
    ) -> float | None:
        """Find the most recent swing high in the lookback window.

        Args:
            data: Full OHLCV DataFrame. Must have 'swing_high' column to be used.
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

    @staticmethod
    def _find_recent_swing_low(
        data: pd.DataFrame, lookback: int = 20
    ) -> float | None:
        """Find the most recent swing low in the lookback window.

        Args:
            data: Full OHLCV DataFrame. Must have 'swing_low' column to be used.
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

    # ------------------------------------------------------------------
    # SQLite persistence
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Initialize SQLite database tables for CISD events."""
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except Exception:
            logger.debug("CISD: failed to init DB", exc_info=True)

    def _connect(self) -> sqlite3.Connection:
        """Open a WAL-mode SQLite connection.

        Returns:
            Open sqlite3.Connection with WAL journal mode enabled.
        """
        conn = sqlite3.connect(str(self._db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    def _log_cisd_event(
        self,
        symbol: str,
        direction: str,
        cisd_ts: str,
        cisd_bar: pd.Series,
        last_delivery_state: str,
        new_delivery_state: str,
        status: str = "PENDING",
        timeframe: str = "5min",
    ) -> None:
        """Persist a detected CISD event to SQLite.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).
            direction: "BULLISH" or "BEARISH".
            cisd_ts: ISO timestamp string of the CISD candle.
            cisd_bar: The CISD candle OHLCV row.
            last_delivery_state: Delivery state that was in force before the CISD.
            new_delivery_state: New delivery state after the CISD.
            status: Event status string (e.g. "PENDING", "TRIGGERED", "EXPIRED").
            timeframe: Chart timeframe string (e.g. "5min", "15min").
        """
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO cisd_events
                        (symbol, timeframe, direction, cisd_candle_time,
                         cisd_candle_open, cisd_candle_close,
                         cisd_candle_high, cisd_candle_low,
                         last_delivery_state, new_delivery_state, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        symbol,
                        timeframe,
                        direction,
                        cisd_ts,
                        float(cisd_bar["open"]),
                        float(cisd_bar["close"]),
                        float(cisd_bar["high"]),
                        float(cisd_bar["low"]),
                        last_delivery_state,
                        new_delivery_state,
                        status,
                    ),
                )
        except Exception:
            logger.debug("CISD: failed to log cisd event", exc_info=True)
