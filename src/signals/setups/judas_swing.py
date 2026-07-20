"""Judas Swing setup — false breakout trap at killzone open.

STATUS: CALIBRATING (2026-03-19)
No backtest data yet. Pending first run to populate tier_lookup.

ICT concept: At the open of a major killzone (London, NY Open, NY PM), smart money
engineers a false break of the prior session's range to trap breakout traders on the
wrong side. The move is called the "Judas" because it betrays the retail traders who
chased the breakout. Once the trap is set (price reverses back inside the range within
30 minutes), the real directional move — the one smart money intended — begins.

Detection logic:
1. At the start of each killzone window, capture the "prior session range":
   - London open  (02:00 ET): prior session = Asia session range (18:00–02:00 ET)
   - NY open      (07:00 ET): prior session = London/Asia overnight (18:00–07:00 ET)
   - NY PM        (13:30 ET): prior session = morning session high/low (07:00–13:30 ET)
2. Monitor the first 30 minutes of the killzone window for a false breakout:
   - LONG (Judas to the downside): price closes BELOW the prior session low,
     then within the same 30-min window closes BACK ABOVE the prior session low.
   - SHORT (Judas to the upside): price closes ABOVE the prior session high,
     then within the same 30-min window closes BACK BELOW the prior session high.
3. Signal generation on the close back inside:
   - LONG entry: close of the bar that reclaims the prior session low.
   - SHORT entry: close of the bar that falls back below the prior session high.
4. Stop:
   - LONG:  Judas swing low - stop_buffer_atr * ATR
   - SHORT: Judas swing high + stop_buffer_atr * ATR
5. Target:
   - LONG:  prior session high
   - SHORT: prior session low
   (or min_rr * risk fallback if the measured target doesn't satisfy min_rr)

Killzone windows checked (US/Eastern):
  London open:  02:00 – 02:30 ET
  NY open:      07:00 – 07:30 ET
  NY PM:        13:30 – 14:00 ET

SQLite table: judas_events tracks every detected Judas pattern with its false-break
price, reversal price, session range, and killzone name.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal, clamp_scan_start_to_today

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent.parent / "data" / "signals.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS judas_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    false_break_price REAL NOT NULL,
    reversal_price REAL NOT NULL,
    session_high REAL NOT NULL,
    session_low REAL NOT NULL,
    killzone TEXT NOT NULL,
    creation_time TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE'
);
CREATE INDEX IF NOT EXISTS idx_judas_symbol ON judas_events (symbol, creation_time);
"""

# ── Killzone window definitions ───────────────────────────────────
# Each tuple: (name, window_open, window_close_30min)
_JUDAS_WINDOWS: list[tuple[str, time, time]] = [
    ("London",  time(2, 0),  time(2, 30)),
    ("NY_Open", time(7, 0),  time(7, 30)),
    ("NY_PM",   time(13, 30), time(14, 0)),
]

# Prior session lookback: how many bars to include when deriving session range.
# At 5-min bars: 36 bars = 3 hours, covers typical killzone preamble session.
_SESSION_LOOKBACK_BARS = 36


@dataclass
class _JudasEvent:
    """Detected Judas swing event awaiting confirmation of the reversal bar."""

    direction: str               # "LONG" or "SHORT"
    false_break_price: float     # Extreme of the Judas move (low for LONG, high for SHORT)
    session_high: float          # Prior session high
    session_low: float           # Prior session low
    session_level: float         # The specific level that was broken (low for LONG, high for SHORT)
    killzone: str                # Name of the killzone window
    bar_index: int               # iloc of the false-break bar


class JudasSwingSetup(Setup):
    """Judas Swing false-breakout reversal detector.

    Identifies false breakouts at killzone opens where price briefly breaks
    the prior session range then immediately reverses back inside. Provides
    a high-probability mean-reversion entry toward the opposite side of the
    prior session range.

    Attributes:
        stop_buffer_atr: ATR multiplier beyond the Judas extreme for stop.
        min_rr: Minimum risk:reward ratio required to emit a signal.
        max_false_break_atr: Maximum size of the false break in ATR units.
            Breaks larger than this are likely real breakouts, not traps.
        db_path: Optional path to SQLite database for event persistence.
    """

    def __init__(
        self,
        stop_buffer_atr: float = 0.2,
        min_rr: float = 1.5,
        max_false_break_atr: float = 1.5,
        db_path: str | None = None,
    ) -> None:
        """Initialize JudasSwingSetup.

        Args:
            stop_buffer_atr: ATR multiplier for stop placement beyond the
                Judas swing extreme.
            min_rr: Minimum acceptable risk:reward ratio.
            max_false_break_atr: Maximum false-break size in ATR units before
                the move is treated as a genuine breakout and skipped.
            db_path: Optional path to SQLite database. Defaults to
                data/signals.db relative to project root.
        """
        self.stop_buffer_atr = stop_buffer_atr
        self.min_rr = min_rr
        self.max_false_break_atr = max_false_break_atr

        _path = Path(db_path) if db_path else DEFAULT_DB_PATH
        _path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = _path
        self._init_db()

        # Track (killzone, direction) combos that have already fired this session
        self._triggered: set[tuple[str, str]] = set()

    @property
    def name(self) -> SetupType:
        """Return the setup type identifier."""
        return SetupType.JUDAS_SWING

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for Judas Swing false-breakout reversals.

        Checks if the most recent bar is within a killzone's first 30 minutes.
        If so, derives the prior session range, then scans the killzone bars
        for a false breakout followed by a reversal back inside the range.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Required columns:
                ``open``, ``high``, ``low``, ``close``, ``volume``, ``atr``.
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, etc.).
            context: Must contain ``instrument``. Optional: ``session``,
                ``regime``, ``mtf_confluence``.

        Returns:
            List of at most one Signal. Empty when no Judas pattern detected.
        """
        instrument = context.get("instrument", "ES")

        required = {"open", "high", "low", "close", "volume", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []
        if not isinstance(data.index, pd.DatetimeIndex):
            return []
        if len(data) < 10:
            return []

        # Get current bar time in US/Eastern
        ts_last = data.index[-1]
        try:
            import zoneinfo
            bar_time = ts_last.astimezone(zoneinfo.ZoneInfo("US/Eastern")).time()
        except Exception:
            bar_time = ts_last.time()

        # Identify which killzone we are in (if any)
        kz_name = self._current_killzone(bar_time)
        if kz_name is None:
            return []

        atr_current = float(data["atr"].iloc[-1])
        if atr_current <= 0:
            return []

        # Find the killzone open bar index (first bar at or after kz_open)
        kz_open_time = next(kz_open for kz, kz_open, _ in _JUDAS_WINDOWS if kz == kz_name)
        kz_start_idx = self._find_killzone_start(data, kz_open_time)
        if kz_start_idx is None or kz_start_idx >= len(data):
            return []

        # Derive prior session range from bars before killzone open
        session_high, session_low = self._derive_session_range(data, kz_start_idx)
        # Fallback: use context-injected prior session range (fixes ETH date-slice issue)
        if session_high <= session_low:
            session_high = context.get("prior_session_high", 0.0)
            session_low = context.get("prior_session_low", 0.0)
        if session_high <= session_low:
            return []

        # Scan killzone bars (from kz_start_idx to current bar) for Judas pattern
        kz_bars = data.iloc[kz_start_idx:]
        if kz_bars.empty:
            return []

        rolling_avg_vol = data["volume"].rolling(20, min_periods=5).mean()
        signals: list[Signal] = []

        judas_event = self._detect_judas(kz_bars, kz_start_idx, session_high, session_low, atr_current, kz_name)
        if judas_event is None:
            return []

        trigger_key = (kz_name, judas_event.direction)
        if trigger_key in self._triggered:
            return []

        # The reversal bar is the last bar of the kz_bars scan (most recent)
        last_idx = len(kz_bars) - 1
        bar = kz_bars.iloc[last_idx]
        ts = kz_bars.index[last_idx]
        atr_val = float(bar.get("atr", atr_current))
        if atr_val <= 0:
            atr_val = atr_current

        avg_vol_abs_idx = kz_start_idx + last_idx
        avg_vol = float(rolling_avg_vol.iloc[avg_vol_abs_idx]) if avg_vol_abs_idx < len(data) else float(bar["volume"])
        if pd.isna(avg_vol) or avg_vol <= 0:
            avg_vol = float(bar["volume"])

        sig = self._build_signal(
            bar=bar,
            ts=ts,
            event=judas_event,
            atr_val=atr_val,
            avg_vol=avg_vol,
            instrument=instrument,
            levels=levels,
            context=context,
        )

        if sig is not None:
            signals.append(sig)
            self._triggered.add(trigger_key)
            self._log_event(
                symbol=instrument,
                event=judas_event,
                reversal_price=float(bar["close"]),
                creation_time=str(ts),
            )

        return signals

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup.

        Returns:
            Dict of tunable parameters used by the backtester.
        """
        return {
            "stop_buffer_atr": self.stop_buffer_atr,
            "min_rr": self.min_rr,
            "max_false_break_atr": self.max_false_break_atr,
        }

    # ------------------------------------------------------------------
    # Judas detection helpers
    # ------------------------------------------------------------------

    def _current_killzone(self, t: time) -> str | None:
        """Return killzone name if t is within the first 30-min window.

        Args:
            t: Current bar time (US/Eastern).

        Returns:
            Killzone name or None.
        """
        for name, kz_open, kz_close in _JUDAS_WINDOWS:
            if kz_open <= t < kz_close:
                return name
        return None

    def _find_killzone_start(
        self,
        data: pd.DataFrame,
        kz_open: time,
    ) -> int | None:
        """Find the iloc of the first bar at or after the killzone open.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex.
            kz_open: The killzone open time (US/Eastern).

        Returns:
            iloc integer, or None if not found.
        """
        try:
            import zoneinfo
            et_tz = zoneinfo.ZoneInfo("US/Eastern")
            for i in range(len(data) - 1, -1, -1):
                t = data.index[i].astimezone(et_tz).time()
                if t < kz_open:
                    return i + 1
            return 0
        except Exception:
            # Fallback: scan without tz conversion
            for i in range(len(data) - 1, -1, -1):
                t = data.index[i].time()
                if t < kz_open:
                    return i + 1
            return 0

    def _derive_session_range(
        self,
        data: pd.DataFrame,
        kz_start_idx: int,
    ) -> tuple[float, float]:
        """Compute prior session high and low from bars before the killzone.

        Takes the most recent _SESSION_LOOKBACK_BARS bars preceding the
        killzone open as the prior session window.

        Args:
            data: Full OHLCV DataFrame.
            kz_start_idx: iloc of the killzone start bar.

        Returns:
            (session_high, session_low) tuple.
        """
        lookback_end = kz_start_idx
        lookback_start = max(0, lookback_end - _SESSION_LOOKBACK_BARS)
        prior = data.iloc[lookback_start:lookback_end]
        if prior.empty:
            return 0.0, 0.0
        return float(prior["high"].max()), float(prior["low"].min())

    def _detect_judas(
        self,
        kz_bars: pd.DataFrame,
        kz_start_idx: int,
        session_high: float,
        session_low: float,
        atr_current: float,
        kz_name: str,
    ) -> _JudasEvent | None:
        """Scan killzone bars for the Judas pattern.

        A Judas short pattern:
          1. A bar closes ABOVE session_high (the false breakout).
          2. A SUBSEQUENT bar closes back BELOW session_high (the reversal).

        A Judas long pattern:
          1. A bar closes BELOW session_low (the false breakout).
          2. A SUBSEQUENT bar closes back ABOVE session_low (the reversal).

        Only the most recent (last) bar can be the reversal bar — we want
        to trigger on the close of the reversal bar.

        Args:
            kz_bars: DataFrame slice from killzone open to current bar.
            kz_start_idx: Absolute iloc offset of kz_bars in full data.
            session_high: Prior session high.
            session_low: Prior session low.
            atr_current: Current ATR for false-break size filter.
            kz_name: Killzone name string.

        Returns:
            _JudasEvent if pattern detected, else None.
        """
        closes = kz_bars["close"].values
        highs = kz_bars["high"].values
        lows = kz_bars["low"].values
        n = len(closes)

        if n < 2:
            return None

        max_false_break = self.max_false_break_atr * atr_current

        # Check Judas SHORT: false break above session_high
        # Last bar must close below session_high (reversal)
        if closes[-1] < session_high:
            # Find the most recent false-break bar before the last bar
            for i in range(n - 2, -1, -1):
                if closes[i] > session_high:
                    break_size = closes[i] - session_high
                    if break_size <= max_false_break:
                        judas_high = float(highs[i])
                        return _JudasEvent(
                            direction="SHORT",
                            false_break_price=max(judas_high, closes[i]),
                            session_high=session_high,
                            session_low=session_low,
                            session_level=session_high,
                            killzone=kz_name,
                            bar_index=kz_start_idx + i,
                        )

        # Check Judas LONG: false break below session_low
        # Last bar must close above session_low (reversal)
        if closes[-1] > session_low:
            for i in range(n - 2, -1, -1):
                if closes[i] < session_low:
                    break_size = session_low - closes[i]
                    if break_size <= max_false_break:
                        judas_low = float(lows[i])
                        return _JudasEvent(
                            direction="LONG",
                            false_break_price=min(judas_low, closes[i]),
                            session_high=session_high,
                            session_low=session_low,
                            session_level=session_low,
                            killzone=kz_name,
                            bar_index=kz_start_idx + i,
                        )

        return None

    # ------------------------------------------------------------------
    # Signal builder
    # ------------------------------------------------------------------

    def _build_signal(
        self,
        bar: pd.Series,
        ts: Any,
        event: _JudasEvent,
        atr_val: float,
        avg_vol: float,
        instrument: str,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> Signal | None:
        """Build a Signal from the detected Judas event.

        Args:
            bar: The reversal bar (close of this bar is the entry).
            ts: Timestamp of the reversal bar.
            event: The detected _JudasEvent.
            atr_val: Current ATR value.
            avg_vol: Rolling 20-bar average volume.
            instrument: Contract symbol string.
            levels: Key levels dict.
            context: Context dict.

        Returns:
            Signal if risk/reward acceptable, else None.
        """
        entry = float(bar["close"])
        bar_vol = float(bar["volume"])

        if event.direction == "LONG":
            stop = event.false_break_price - self.stop_buffer_atr * atr_val
            risk = entry - stop
            if risk <= 0:
                return None
            target = self._find_target_long(entry, event, levels, atr_val, risk)
            rr = (target - entry) / risk
            if rr < self.min_rr:
                return None

            scores = self._score(
                event=event,
                atr_val=atr_val,
                rr=rr,
                bar_volume=bar_vol,
                avg_volume=avg_vol,
                context=context,
                levels=levels,
            )

            notes = (
                f"JUDAS SWING LONG — {event.killzone} killzone. "
                f"Price broke below prior session low {event.session_low:.2f} "
                f"(Judas low: {event.false_break_price:.2f}), then reclaimed it. "
                f"Entry at close {entry:.2f}. "
                f"Stop {stop:.2f} (below Judas low {event.false_break_price:.2f} - {self.stop_buffer_atr}xATR). "
                f"Target {target:.2f} (prior session high {event.session_high:.2f}). "
                f"R:R {rr:.1f}. Regime: {context.get('regime', 'N/A')}"
            )
            direction = Direction.LONG

        else:  # SHORT
            stop = event.false_break_price + self.stop_buffer_atr * atr_val
            risk = stop - entry
            if risk <= 0:
                return None
            target = self._find_target_short(entry, event, levels, atr_val, risk)
            rr = (entry - target) / risk
            if rr < self.min_rr:
                return None

            scores = self._score(
                event=event,
                atr_val=atr_val,
                rr=rr,
                bar_volume=bar_vol,
                avg_volume=avg_vol,
                context=context,
                levels=levels,
            )

            notes = (
                f"JUDAS SWING SHORT — {event.killzone} killzone. "
                f"Price broke above prior session high {event.session_high:.2f} "
                f"(Judas high: {event.false_break_price:.2f}), then fell back below it. "
                f"Entry at close {entry:.2f}. "
                f"Stop {stop:.2f} (above Judas high {event.false_break_price:.2f} + {self.stop_buffer_atr}xATR). "
                f"Target {target:.2f} (prior session low {event.session_low:.2f}). "
                f"R:R {rr:.1f}. Regime: {context.get('regime', 'N/A')}"
            )
            direction = Direction.SHORT

        sig = Signal(
            timestamp=ts,
            instrument=instrument,
            setup_type=SetupType.JUDAS_SWING,
            direction=direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            score_breakdown=scores,
            context={**context, "killzone": event.killzone},
            notes=notes,
        )
        sig.compute_tp_levels()
        return sig

    # ------------------------------------------------------------------
    # Target helpers
    # ------------------------------------------------------------------

    def _find_target_long(
        self,
        entry: float,
        event: _JudasEvent,
        levels: dict[str, float],
        atr: float,
        risk: float,
    ) -> float:
        """Find long target: prior session high, then key levels, then fallback.

        Args:
            entry: Entry price.
            event: The Judas event (for session_high).
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points.

        Returns:
            Target price.
        """
        # Primary: prior session high
        if event.session_high > entry + 0.5 * atr:
            if (event.session_high - entry) / risk >= self.min_rr:
                return event.session_high

        # Secondary: key levels above entry
        candidates: list[float] = []
        for key in ("pdh", "onh", "or_high"):
            val = levels.get(key)
            if val is not None and float(val) > entry + 0.5 * atr:
                candidates.append(float(val))
        if candidates:
            nearest = min(candidates)
            if (nearest - entry) / risk >= self.min_rr:
                return nearest

        return entry + risk * self.min_rr

    def _find_target_short(
        self,
        entry: float,
        event: _JudasEvent,
        levels: dict[str, float],
        atr: float,
        risk: float,
    ) -> float:
        """Find short target: prior session low, then key levels, then fallback.

        Args:
            entry: Entry price.
            event: The Judas event (for session_low).
            levels: Key levels dict.
            atr: Current ATR value.
            risk: Risk in points.

        Returns:
            Target price.
        """
        # Primary: prior session low
        if event.session_low > 0 and event.session_low < entry - 0.5 * atr:
            if (entry - event.session_low) / risk >= self.min_rr:
                return event.session_low

        # Secondary: key levels below entry
        candidates: list[float] = []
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
        event: _JudasEvent,
        atr_val: float,
        rr: float,
        bar_volume: float,
        avg_volume: float,
        context: dict[str, Any],
        levels: dict[str, float],
    ) -> dict[str, float]:
        """Compute six-dimension score breakdown for a Judas Swing signal.

        Args:
            event: The detected Judas event.
            atr_val: Current ATR value.
            rr: Risk:reward ratio.
            bar_volume: Volume on the reversal bar.
            avg_volume: Rolling 20-bar average volume.
            context: Context dict.
            levels: Key levels dict.

        Returns:
            Dict with six scoring dimensions in [0.0, 1.0].
        """
        # Pattern quality: Judas sweeps are naturally high quality
        # Boost if the false break was small (tight trap = cleaner signal)
        false_break_size = abs(
            event.false_break_price - event.session_level
        )
        fb_ratio = false_break_size / atr_val if atr_val > 0 else 0.5
        if fb_ratio <= 0.3:
            pattern = 0.90    # Very tight trap — excellent
        elif fb_ratio <= 0.6:
            pattern = 0.80
        else:
            pattern = max(0.60, 0.80 - (fb_ratio - 0.6) * 0.3)
        pattern = min(1.0, pattern)

        # Level confluence: check if session_level aligns with key levels
        confluence = self._level_confluence(event.session_level, levels, atr_val)

        # Volume: reversal bar should be higher than false-break bar ideally;
        # use simple ratio vs average
        vol_ratio = bar_volume / avg_volume if avg_volume > 0 else 1.0
        if vol_ratio >= 1.3:
            volume = min(1.0, 0.7 + (vol_ratio - 1.0) * 0.15)
        elif vol_ratio >= 1.0:
            volume = 0.65
        else:
            volume = max(0.3, vol_ratio * 0.65)

        # Context alignment: Judas works best at killzone opens
        ctx = 0.75   # Base: high because we only fire during killzone
        if event.killzone == "NY_Open":
            ctx = 0.90   # NY open is the most reliable
        elif event.killzone == "London":
            ctx = 0.85
        # Regime: mean-reversion, so RANGING or TRENDING both OK
        regime = context.get("regime", "")
        if regime == "CHOPPY":
            ctx = max(0.3, ctx - 0.20)
        ctx = min(1.0, ctx)

        rr_score = min(1.0, rr / 3.0)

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
        """Score how many key levels are near the given price.

        Args:
            price: Price to check (session boundary level).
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
        """Initialize SQLite database and create judas_events table."""
        try:
            conn = sqlite3.connect(str(self._db_path), timeout=5)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            conn.commit()
            conn.close()
        except Exception:
            logger.debug("JudasSwing: failed to init DB", exc_info=True)

    def _log_event(
        self,
        symbol: str,
        event: _JudasEvent,
        reversal_price: float,
        creation_time: str,
    ) -> None:
        """Persist a detected Judas event to SQLite.

        Args:
            symbol: Instrument symbol (ES, NQ, GC).
            event: The _JudasEvent being logged.
            reversal_price: Close price of the reversal bar (entry price).
            creation_time: ISO timestamp string.
        """
        try:
            conn = sqlite3.connect(str(self._db_path), timeout=5)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                INSERT INTO judas_events
                    (symbol, direction, false_break_price, reversal_price,
                     session_high, session_low, killzone, creation_time, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    event.direction,
                    event.false_break_price,
                    reversal_price,
                    event.session_high,
                    event.session_low,
                    event.killzone,
                    creation_time,
                    "TRIGGERED",
                ),
            )
            conn.commit()
            conn.close()
        except Exception:
            logger.debug("JudasSwing: failed to log event", exc_info=True)
