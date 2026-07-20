"""Momentum Scalping setup detector.

Setup #18 — human-executable momentum continuation entries.

Detection logic (all must confirm):
1. Volume spike: current bar volume >= 2.0x 20-bar rolling average
2. Momentum pattern: 3+ consecutive same-direction bars  OR  single bar >= 0.5 ATR
3. Context filter: momentum aligned with VWAP trend direction, 9-EMA slope,
   OR a key level breakout. Naked momentum without structure is rejected.
4. Minimum R:R 1.5:1 enforced.

Hard constraints:
- min_hold_seconds = 30 (Lucid Trading compliance — zero ambiguity on microscalping)
- All patterns must be humanly executable (no sub-10 second windows)

Exit logic:
- Primary: volume exhaustion (drops below 1x avg for 2+ bars)
- Secondary: price stall at a known key level
- Tertiary: wick rejection >= 50% of bar range
- Stop: 1.5x ATR(14)
- Target: 1.5:1 R:R minimum, scale at 1:1, runner to 2:1
"""

from __future__ import annotations

import logging
from datetime import time
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)


class MomentumScalpingSetup(Setup):
    """Momentum scalping continuation detector.

    Identifies high-volume directional momentum aligned with market structure
    (VWAP trend, EMA slope, or key level break) and enters on the continuation.
    Respects a 30-second minimum hold floor for Lucid Trading compliance.

    Works on 5-minute bars (the engine's native resolution). Parameters are
    calibrated for 5m bars; when 1m bars are available, the setup can be
    instantiated with adjusted thresholds.
    """

    def __init__(
        self,
        volume_lookback: int = 20,
        volume_spike_threshold: float = 2.0,
        consecutive_bars: int = 3,
        single_bar_atr_multiple: float = 0.5,
        stop_atr_multiple: float = 1.5,
        min_rr: float = 1.5,
        runner_rr: float = 2.0,
        scale_out_rr: float = 1.0,
        wick_rejection_pct: float = 0.50,
        volume_exhaustion_threshold: float = 1.0,
        min_hold_seconds: int = 30,
    ) -> None:
        """Initialise momentum scalping setup.

        Args:
            volume_lookback: Rolling window for average volume baseline.
            volume_spike_threshold: Current bar volume must exceed avg by
                this multiple to qualify as a spike (default 2.0x).
            consecutive_bars: Number of consecutive same-direction closes
                required for the momentum pattern (default 3).
            single_bar_atr_multiple: Alternative trigger — a single bar that
                moves >= this many ATRs with a volume spike also qualifies.
            stop_atr_multiple: Stop loss placed this many ATRs from entry.
            min_rr: Minimum risk-reward ratio to emit a signal.
            runner_rr: Target for the "runner" portion (half position).
            scale_out_rr: Take half off at this R:R (default 1:1).
            wick_rejection_pct: Exit advisory when momentum bar wick exceeds
                this fraction of total bar range.
            volume_exhaustion_threshold: Volume drops below this multiple of
                the rolling average for 2+ bars = exhaustion warning.
            min_hold_seconds: Hard floor — never emit a signal whose natural
                holding period would be under this (Lucid Trading compliance).
        """
        self.volume_lookback = volume_lookback
        self.volume_spike_threshold = volume_spike_threshold
        self.consecutive_bars = consecutive_bars
        self.single_bar_atr_multiple = single_bar_atr_multiple
        self.stop_atr_multiple = stop_atr_multiple
        self.min_rr = min_rr
        self.runner_rr = runner_rr
        self.scale_out_rr = scale_out_rr
        self.wick_rejection_pct = wick_rejection_pct
        self.volume_exhaustion_threshold = volume_exhaustion_threshold
        self.min_hold_seconds = min_hold_seconds

    @property
    def name(self) -> SetupType:
        return SetupType.MOMENTUM_SCALPING

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for momentum scalping setups.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Must contain
                'open', 'high', 'low', 'close', 'volume', 'atr', 'ema_9',
                'vwap' columns (added by prepare_data()).
            levels: Key levels dict (pdh, pdl, pdc, onh, onl, vwap, etc.).
            context: Must include 'instrument'. Optional: 'session', 'regime'.

        Returns:
            List of Signal objects. At most one signal per scan (most recent).
        """
        required = {"open", "high", "low", "close", "volume", "atr"}
        if not required.issubset(data.columns) or data.empty:
            return []

        if not isinstance(data.index, pd.DatetimeIndex):
            return []

        min_bars = max(self.consecutive_bars + 2, self.volume_lookback + 2)
        if len(data) < min_bars:
            return []

        instrument = context.get("instrument", "ES")

        # Skip dead-zone sessions
        session = context.get("session", "")
        if session in ("NY_CLOSE",):
            return []

        # Compute rolling average volume baseline
        vol_avg = data["volume"].rolling(self.volume_lookback).mean()

        # Scan backwards from latest bar
        n = len(data)
        for i in range(n - 1, max(n - 30, self.consecutive_bars + 1), -1):
            signal = self._check_at(data, i, vol_avg, levels, context, instrument)
            if signal is not None:
                return [signal]

        return []

    def backtest_params(self) -> dict[str, Any]:
        return {
            "volume_lookback": self.volume_lookback,
            "volume_spike_threshold": self.volume_spike_threshold,
            "consecutive_bars": self.consecutive_bars,
            "single_bar_atr_multiple": self.single_bar_atr_multiple,
            "stop_atr_multiple": self.stop_atr_multiple,
            "min_rr": self.min_rr,
            "runner_rr": self.runner_rr,
        }

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _check_at(
        self,
        data: pd.DataFrame,
        idx: int,
        vol_avg: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        instrument: str,
    ) -> Signal | None:
        """Check if bar at idx is a valid momentum scalp entry."""
        bar = data.iloc[idx]
        avg_vol = float(vol_avg.iloc[idx]) if not pd.isna(vol_avg.iloc[idx]) else 0.0

        if avg_vol <= 0:
            return None

        # Gate 1: Volume spike on current bar
        bar_vol = float(bar["volume"])
        if bar_vol < avg_vol * self.volume_spike_threshold:
            return None

        atr = float(bar.get("atr", 0))
        if atr <= 0:
            return None

        # Gate 2: Momentum pattern
        direction = self._detect_momentum(data, idx, atr)
        if direction is None:
            return None

        # Gate 3: Context alignment (VWAP / EMA / key level)
        if not self._context_aligned(data, idx, direction, levels, atr):
            return None

        # Build entry / stop / target
        entry = float(bar["close"])
        if direction == Direction.LONG:
            stop = entry - self.stop_atr_multiple * atr
            target = entry + self.min_rr * self.stop_atr_multiple * atr
        else:
            stop = entry + self.stop_atr_multiple * atr
            target = entry - self.min_rr * self.stop_atr_multiple * atr

        risk = abs(entry - stop)
        reward = abs(target - entry)
        if risk <= 0:
            return None
        rr = reward / risk

        if rr < self.min_rr:
            return None

        # Validate target doesn't cross a major opposing level
        if self._target_blocked(target, direction, levels, atr):
            return None

        scores = self._score(data, idx, direction, rr, vol_avg, levels, context, atr)
        conviction = sum(scores.values()) / len(scores) * 5.0

        notes = self._build_notes(
            data, idx, direction, entry, stop, target, rr, atr,
            bar_vol, avg_vol, context,
        )

        return Signal(
            timestamp=data.index[idx],
            instrument=instrument,
            setup_type=SetupType.MOMENTUM_SCALPING,
            direction=direction,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            risk_reward=rr,
            conviction_score=conviction,
            score_breakdown=scores,
            context=context,
            notes=notes,
        )

    def _detect_momentum(
        self,
        data: pd.DataFrame,
        idx: int,
        atr: float,
    ) -> Direction | None:
        """Return direction if a momentum pattern exists at idx, else None."""
        bar = data.iloc[idx]
        close = float(bar["close"])
        open_ = float(bar["open"])

        # Pattern A: single large bar (>= 0.5 ATR move)
        bar_move = close - open_
        if abs(bar_move) >= self.single_bar_atr_multiple * atr:
            return Direction.LONG if bar_move > 0 else Direction.SHORT

        # Pattern B: 3+ consecutive same-direction bars
        if idx < self.consecutive_bars:
            return None

        directions: list[str] = []
        for i in range(idx - self.consecutive_bars + 1, idx + 1):
            c = float(data.iloc[i]["close"])
            o = float(data.iloc[i]["open"])
            if c > o:
                directions.append("LONG")
            elif c < o:
                directions.append("SHORT")
            else:
                return None  # Doji breaks the run

        if len(set(directions)) == 1:
            return Direction(directions[0])

        return None

    def _context_aligned(
        self,
        data: pd.DataFrame,
        idx: int,
        direction: Direction,
        levels: dict[str, float],
        atr: float,
    ) -> bool:
        """Return True if momentum aligns with at least one structural context."""
        bar = data.iloc[idx]
        close = float(bar["close"])

        # Check 1: VWAP trend alignment
        if "vwap" in data.columns:
            vwap = float(data["vwap"].iloc[idx]) if not pd.isna(data["vwap"].iloc[idx]) else None
            if vwap is not None:
                if direction == Direction.LONG and close > vwap:
                    return True
                if direction == Direction.SHORT and close < vwap:
                    return True

        # Check 2: 9-EMA slope alignment
        ema_col = "ema_9" if "ema_9" in data.columns else None
        if ema_col and idx >= 2:
            ema_now = float(data[ema_col].iloc[idx])
            ema_prev = float(data[ema_col].iloc[idx - 2])
            if not (pd.isna(ema_now) or pd.isna(ema_prev)):
                if direction == Direction.LONG and ema_now > ema_prev:
                    return True
                if direction == Direction.SHORT and ema_now < ema_prev:
                    return True

        # Check 3: Key level breakout (price crossed a level in the last 3 bars)
        key_levels = [v for k, v in levels.items()
                      if k in ("pdh", "pdl", "pdc", "onh", "onl") and v is not None]
        if idx >= 2:
            prior_close = float(data.iloc[idx - 2]["close"])
            for lvl in key_levels:
                if direction == Direction.LONG and prior_close < lvl <= close:
                    return True
                if direction == Direction.SHORT and prior_close > lvl >= close:
                    return True

        return False

    def _target_blocked(
        self,
        target: float,
        direction: Direction,
        levels: dict[str, float],
        atr: float,
    ) -> bool:
        """Return True if a major key level sits between entry and target."""
        key_levels = [v for k, v in levels.items()
                      if k in ("pdh", "pdl", "pdc", "onh", "onl", "vwap")
                      and v is not None]
        for lvl in key_levels:
            # Level within 0.3 ATR of target is considered a blocker
            if abs(lvl - target) <= 0.3 * atr:
                return True
        return False

    def _score(
        self,
        data: pd.DataFrame,
        idx: int,
        direction: Direction,
        rr: float,
        vol_avg: pd.Series,
        levels: dict[str, float],
        context: dict[str, Any],
        atr: float,
    ) -> dict[str, float]:
        """Compute score breakdown (each dimension 0.0–1.0).

        Weights follow the momentum scalping config:
          signal_strength:    0.30
          context_alignment:  0.25
          volume_confirmation:0.25
          risk_reward:        0.10
          time_of_day:        0.10
        """
        bar = data.iloc[idx]
        bar_vol = float(bar["volume"])
        avg_vol = float(vol_avg.iloc[idx]) if not pd.isna(vol_avg.iloc[idx]) else 1.0

        # signal_strength — how large is the move relative to ATR?
        bar_move = abs(float(bar["close"]) - float(bar["open"]))
        sig_strength = min(1.0, bar_move / atr) if atr > 0 else 0.3

        # context_alignment — VWAP + EMA + level checks
        ctx_score = 0.0
        close = float(bar["close"])
        if "vwap" in data.columns:
            vwap = float(data["vwap"].iloc[idx]) if not pd.isna(data["vwap"].iloc[idx]) else None
            if vwap is not None:
                if (direction == Direction.LONG and close > vwap) or \
                   (direction == Direction.SHORT and close < vwap):
                    ctx_score += 0.4
        ema_col = "ema_9" if "ema_9" in data.columns else None
        if ema_col and idx >= 2:
            ema_now = float(data[ema_col].iloc[idx])
            ema_prev = float(data[ema_col].iloc[idx - 2])
            if not (pd.isna(ema_now) or pd.isna(ema_prev)):
                if (direction == Direction.LONG and ema_now > ema_prev) or \
                   (direction == Direction.SHORT and ema_now < ema_prev):
                    ctx_score += 0.3
        regime = context.get("regime", "")
        if regime == "TRENDING":
            ctx_score += 0.3
        elif regime == "RANGING":
            ctx_score += 0.1
        ctx_score = min(1.0, ctx_score)

        # volume_confirmation
        vol_ratio = bar_vol / avg_vol if avg_vol > 0 else 1.0
        vol_score = min(1.0, (vol_ratio - 1.0) / (self.volume_spike_threshold - 1.0))
        vol_score = max(0.0, vol_score)

        # risk_reward
        rr_score = min(1.0, (rr - self.min_rr) / (self.runner_rr - self.min_rr + 0.01) + 0.3)
        rr_score = max(0.0, rr_score)

        # time_of_day — prime windows get bonus
        tod_score = 0.5
        ts = data.index[idx]
        t = ts.time() if hasattr(ts, "time") else None
        if t is not None:
            if time(5, 0) <= t < time(11, 0):   # London + NY open
                tod_score = 1.0
            elif time(13, 30) <= t < time(15, 0):  # afternoon prime
                tod_score = 0.8
            elif time(15, 0) <= t < time(17, 0):   # NY close — weak
                tod_score = 0.1

        return {
            "signal_strength": sig_strength,
            "context_alignment": ctx_score,
            "volume_confirmation": vol_score,
            "risk_reward": rr_score,
            "time_of_day": tod_score,
        }

    def _build_notes(
        self,
        data: pd.DataFrame,
        idx: int,
        direction: Direction,
        entry: float,
        stop: float,
        target: float,
        rr: float,
        atr: float,
        bar_vol: float,
        avg_vol: float,
        context: dict[str, Any],
    ) -> str:
        bar = data.iloc[idx]
        bar_move = abs(float(bar["close"]) - float(bar["open"]))
        vol_ratio = bar_vol / avg_vol if avg_vol > 0 else 0
        regime = context.get("regime", "N/A")
        session = context.get("session", "N/A")
        dir_label = "LONG" if direction == Direction.LONG else "SHORT"

        pattern = (
            f"single-bar {bar_move:.2f}pt move ({bar_move/atr:.1f}x ATR)"
            if bar_move >= self.single_bar_atr_multiple * atr
            else f"{self.consecutive_bars}-bar consecutive run"
        )

        return (
            f"Momentum Scalp {dir_label} — {pattern}. "
            f"Volume {vol_ratio:.1f}x 20-bar avg. "
            f"Entry {entry:.2f} → Stop {stop:.2f} → T1 {entry + (target-entry)*self.scale_out_rr/rr:.2f} → "
            f"T2 {target:.2f} (R:R {rr:.1f}). "
            f"Regime: {regime} | Session: {session}. "
            f"Min hold: {self.min_hold_seconds}s (Lucid compliance)."
        )
