"""Signal quality gate — rejects negative-EV and sub-threshold R:R signals.

This module is the LAST filter before signals reach the dashboard or Discord.
It computes expected value from historical win rate and R:R, and rejects
signals that would lose money over time.

Insertion points:
  1. brain.py evaluate_all() — filters BrainDecisions before returning
  2. sim_engine.py — secondary safety net before trade entry
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Per-strategy R:R floors (from CLAUDE.md Hard Blocks section)
# Strategies with naturally tight stops need lower R:R floors
RR_FLOORS: dict[str, float] = {
    "ORB": 0.3,
    "OR_FAILURE": 0.3,
    "MOMENTUM_SCALPING": 0.3,
    "VWAP_REVERSION": 0.5,
    "LEVEL_REJECTION": 0.5,
}
DEFAULT_RR_FLOOR = 1.0


def get_rr_floor(setup_type: str) -> float:
    """Return the minimum R:R for a given strategy."""
    return RR_FLOORS.get(setup_type, DEFAULT_RR_FLOOR)


def compute_ev(win_rate: float, risk_reward: float) -> float:
    """Compute expected value per unit of risk.

    EV = (win_rate * R:R) - (1 - win_rate)

    Positive EV means the signal is profitable over many trades.
    A win_rate of 0.5 with R:R of 1.5 gives EV = 0.5*1.5 - 0.5 = +0.25
    A win_rate of 0.36 with R:R of 0.4 gives EV = 0.36*0.4 - 0.64 = -0.496
    """
    if win_rate <= 0 or risk_reward <= 0:
        return -1.0
    return (win_rate * risk_reward) - (1.0 - win_rate)


def gate_signal(
    setup_type: str,
    risk_reward: float,
    tier_data: dict[str, Any],
) -> tuple[bool, str, float]:
    """Check if a signal passes the quality gate.

    Args:
        setup_type: Strategy name (e.g., "FAIR_VALUE_GAP")
        risk_reward: Signal's risk/reward ratio
        tier_data: Dict from tier_lookup.get_tier() with keys: wr, trades, tier

    Returns:
        (passed, reason, ev) tuple.
        passed: True if signal should be shown/traded.
        reason: Human-readable explanation.
        ev: Computed expected value per unit risk.
    """
    win_rate_pct = tier_data.get("wr", 50.0)
    trades = tier_data.get("trades", 0)
    win_rate = win_rate_pct / 100.0

    # R:R floor check
    rr_floor = get_rr_floor(setup_type)
    if risk_reward < rr_floor:
        return False, f"R:R {risk_reward:.2f} below {setup_type} floor {rr_floor:.1f}", -1.0

    # EV check — only enforce when we have enough historical data
    ev = compute_ev(win_rate, risk_reward)
    if trades >= 10 and ev <= 0:
        return (
            False,
            f"Negative EV: WR {win_rate_pct:.0f}% x R:R {risk_reward:.2f} = EV {ev:.3f}",
            ev,
        )

    # Passed
    return True, "passed", ev


def gate_brain_decisions(decisions: list, log_rejected: bool = True) -> list:
    """Filter a list of BrainDecision objects, removing negative-EV signals.

    This is called at the end of TheBrain.evaluate_all() to ensure
    no negative-EV signal ever reaches the dashboard or Discord.

    Args:
        decisions: List of BrainDecision objects from brain scoring.
        log_rejected: Whether to log rejected signals for analysis.

    Returns:
        Filtered list with only positive-EV decisions.
    """
    from src.signals.tier_lookup import get_tier

    passed = []
    rejected_count = 0

    for decision in decisions:
        sig = decision.signal
        setup_name = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)

        # Get tier data for this signal's specific combo
        # Reuse the brain's session classification
        from src.signals.brain import _extract_level_type_from_notes, _classify_signal_session
        level_type = _extract_level_type_from_notes(sig.notes)
        sig_session = _classify_signal_session(sig.timestamp)
        tier_data = get_tier(setup_name, level_type, sig.instrument, sig_session)

        ok, reason, ev = gate_signal(setup_name, sig.risk_reward, tier_data)

        if ok:
            # Attach EV to the decision for downstream use (dashboard, Discord)
            if not hasattr(decision, '_ev'):
                decision.ev = ev
            passed.append(decision)
        else:
            rejected_count += 1
            if log_rejected:
                logger.info(
                    "Quality gate REJECTED: %s %s %s — %s",
                    setup_name, sig.instrument, sig.direction.value if hasattr(sig.direction, 'value') else sig.direction,
                    reason,
                )

    if rejected_count > 0:
        logger.info("Quality gate: %d passed, %d rejected", len(passed), rejected_count)

    return passed
