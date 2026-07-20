"""ICT Killzone Filter — meta-strategy that boosts signals firing during institutional flow windows.

STATUS: CALIBRATING (2026-03-19)
No independent backtest data. Scores are derived from the underlying signal's data.

ICT concept: Killzones are time windows when institutional orders flood the market —
London open, NY open, and NY afternoon. Signals that fire WITHIN the first 15 minutes
of these windows get a conviction boost because the timing aligns with smart-money
participation. This does NOT generate its own entries; it re-wraps matching signals
from other strategies (FVG, LEVEL_BREAK, MSS, CHoCH, BoS) with improved scoring.

Detection logic:
1. Check if the current bar's time falls within any killzone's first 15-minute window.
2. Scan context["all_signals"] for signals on the same instrument.
3. For each matching signal, emit a KILLZONE-typed copy with:
   - pattern_quality boosted to max(original, 0.80) — clean institutional timing
   - context_alignment forced to 0.90 — institutional flow confirmation
   - All other score dimensions copied from the underlying signal
4. Entry/stop/target are copied verbatim from the underlying signal.

Killzones (US/Eastern):
  London      02:00 – 05:00 ET  (first 15 min: 02:00 – 02:15)
  NY Open     07:00 – 10:00 ET  (first 15 min: 07:00 – 07:15)
  NY PM       13:30 – 16:00 ET  (first 15 min: 13:30 – 13:45)

SQLite: No per-event table needed — events are ephemeral boosts of upstream signals.
"""

from __future__ import annotations

import logging
from datetime import time
from typing import Any

import pandas as pd

from src.signals.models import Direction, Setup, SetupType, Signal

logger = logging.getLogger(__name__)

# ── Killzone definitions ───────────────────────────────────────────
# Each tuple: (name, window_open, window_close, first_15_end)
# All times in US/Eastern.
_KILLZONES: list[tuple[str, time, time, time]] = [
    ("London",   time(2, 0),  time(5, 0),  time(2, 15)),
    ("NY_Open",  time(7, 0),  time(10, 0), time(7, 15)),
    ("NY_PM",    time(13, 30), time(16, 0), time(13, 45)),
]

# Strategies whose signals are eligible for killzone boosting.
_ELIGIBLE_SETUPS: frozenset[str] = frozenset({
    "FAIR_VALUE_GAP",
    "LEVEL_BREAK",
    "MARKET_STRUCTURE_SHIFT",
    "CHOCH",
    "BOS",
    "LEVEL_REJECTION",
    "ORDER_BLOCK",
    "JUDAS_SWING",
})


def _current_killzone(t: time) -> str | None:
    """Return the killzone name if *t* falls in the first 15 min, else None.

    Args:
        t: Time in US/Eastern (naive time object).

    Returns:
        Killzone name string, or None if not in any killzone open window.
    """
    for name, kz_open, kz_close, first15_end in _KILLZONES:
        if kz_open <= t < first15_end:
            return name
    return None


class KillzoneSetup(Setup):
    """ICT Killzone meta-strategy — boosts signals that fire in institutional windows.

    Does NOT generate standalone signals. Reads ``context["all_signals"]``,
    finds eligible signals on the same instrument, and re-emits them with
    improved timing scores when the current bar is within the first 15 minutes
    of a London / NY-Open / NY-PM killzone.

    Attributes:
        min_rr: Minimum risk:reward to carry through from the underlying signal.
        base_pattern_floor: Minimum pattern_quality score applied after boost.
        context_alignment_boost: Fixed context_alignment value for killzone signals.
    """

    def __init__(
        self,
        min_rr: float = 1.5,
        base_pattern_floor: float = 0.80,
        context_alignment_boost: float = 0.90,
    ) -> None:
        """Initialize the KillzoneSetup.

        Args:
            min_rr: Minimum R:R required on the underlying signal. Signals
                below this are not re-emitted.
            base_pattern_floor: Minimum pattern_quality after the killzone
                boost. Underlying signals with higher pattern_quality keep
                their score; lower ones are raised to this floor.
            context_alignment_boost: Fixed context_alignment score assigned
                to all killzone-boosted signals.
        """
        self.min_rr = min_rr
        self.base_pattern_floor = base_pattern_floor
        self.context_alignment_boost = context_alignment_boost

    @property
    def name(self) -> SetupType:
        """Return the setup type identifier."""
        return SetupType.KILLZONE

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def scan(
        self,
        data: pd.DataFrame,
        levels: dict[str, float],
        context: dict[str, Any],
    ) -> list[Signal]:
        """Scan for killzone-boosted signal opportunities.

        Checks whether the most recent bar's timestamp falls within the first
        15 minutes of any ICT killzone. If yes, iterates upstream signals in
        ``context["all_signals"]`` and re-emits eligible ones with boosted scores.

        Args:
            data: OHLCV DataFrame with tz-aware DatetimeIndex. Only the index
                timestamp of the last bar is used (for time-of-day check).
            levels: Key levels dict — passed through to the emitted Signal's
                context unchanged.
            context: Must contain ``instrument``. Optionally contains
                ``all_signals`` (list[Signal]) — signals from other strategies
                on the same run. Without it, this setup emits nothing.

        Returns:
            List of KILLZONE-typed Signal objects (one per eligible upstream
            signal). Empty if not in a killzone window or no eligible signals.
        """
        if data.empty or not isinstance(data.index, pd.DatetimeIndex):
            return []

        instrument = context.get("instrument", "ES")
        ts = data.index[-1]

        # Get bar time in US/Eastern (or use naive if tz conversion fails)
        try:
            import zoneinfo
            bar_time = ts.astimezone(zoneinfo.ZoneInfo("US/Eastern")).time()
        except Exception:
            bar_time = ts.time()

        kz_name = _current_killzone(bar_time)
        if kz_name is None:
            return []

        all_signals: list[Signal] = context.get("all_signals", [])
        if not all_signals:
            return []

        boosted: list[Signal] = []
        for sig in all_signals:
            if sig.instrument != instrument:
                continue

            setup_val = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
            if setup_val not in _ELIGIBLE_SETUPS:
                continue

            if sig.risk_reward < self.min_rr:
                continue

            boosted_sig = self._boost_signal(sig, kz_name, ts)
            if boosted_sig is not None:
                boosted.append(boosted_sig)

        if boosted:
            logger.debug(
                "Killzone[%s] boosted %d signal(s) for %s",
                kz_name, len(boosted), instrument,
            )

        # Return at most one (highest R:R) to avoid flooding
        if boosted:
            boosted.sort(key=lambda s: s.risk_reward, reverse=True)
            return [boosted[0]]
        return []

    def backtest_params(self) -> dict[str, Any]:
        """Return default backtest parameters for this setup.

        Returns:
            Dict of tunable parameters used by the backtester.
        """
        return {
            "min_rr": self.min_rr,
            "base_pattern_floor": self.base_pattern_floor,
            "context_alignment_boost": self.context_alignment_boost,
        }

    # ------------------------------------------------------------------
    # Signal boost logic
    # ------------------------------------------------------------------

    def _boost_signal(
        self,
        original: Signal,
        kz_name: str,
        current_ts: Any,
    ) -> Signal | None:
        """Create a killzone-boosted copy of the original signal.

        Copies all trade parameters (entry, stop, target) verbatim. Adjusts
        pattern_quality up to the floor and forces context_alignment to the
        killzone boost value.

        Args:
            original: The upstream signal being boosted.
            kz_name: Name of the active killzone (for notes).
            current_ts: Timestamp of the current bar (used as signal timestamp).

        Returns:
            New KILLZONE Signal, or None if the score dict is missing required
            keys (should never happen with well-formed upstream signals).
        """
        orig_scores = dict(original.score_breakdown)

        # Apply boosts
        orig_pq = orig_scores.get("pattern_quality", 0.5)
        boosted_pq = max(orig_pq, self.base_pattern_floor)
        boosted_scores = {**orig_scores}
        boosted_scores["pattern_quality"] = round(boosted_pq, 4)
        boosted_scores["context_alignment"] = round(self.context_alignment_boost, 4)

        orig_setup = (
            original.setup_type.value
            if hasattr(original.setup_type, "value")
            else str(original.setup_type)
        )
        notes = (
            f"KILLZONE ({kz_name}) boost on {orig_setup} {original.direction.value} signal. "
            f"Entry {original.entry_price:.2f}, Stop {original.stop_price:.2f}, "
            f"Target {original.target_price:.2f} (R:R {original.risk_reward:.1f}). "
            f"pattern_quality: {orig_pq:.2f} → {boosted_pq:.2f}. "
            f"context_alignment forced to {self.context_alignment_boost:.2f} "
            f"(institutional flow window)."
        )

        sig = Signal(
            timestamp=current_ts,
            instrument=original.instrument,
            setup_type=SetupType.KILLZONE,
            direction=original.direction,
            entry_price=original.entry_price,
            stop_price=original.stop_price,
            target_price=original.target_price,
            risk_reward=original.risk_reward,
            score_breakdown=boosted_scores,
            context={**original.context, "killzone": kz_name, "source_setup": orig_setup},
            notes=notes,
        )
        sig.compute_tp_levels()
        return sig
