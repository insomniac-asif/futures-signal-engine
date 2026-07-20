"""Signal tier classification -- thin wrapper around tier_lookup.

Used by sim_engine for Discord alerts and AI explanations.
"""

from __future__ import annotations

from typing import Any

from src.signals.models import Signal
from src.signals.tier_lookup import get_tier


def classify_signal_tier(signal: Signal) -> dict[str, Any]:
    """Classify a signal's tier using the data-driven tier lookup."""
    setup = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)

    level_type = "unknown"
    if signal.notes:
        n = signal.notes.lower()
        for lt in ["onl", "onh", "or_high", "or_low", "pdh", "pdc"]:
            if lt in n:
                level_type = lt
                break

    session = "OTHER"
    if signal.timestamp:
        from datetime import time
        t = signal.timestamp.time() if hasattr(signal.timestamp, "time") else time(12, 0)
        if time(18, 0) <= t or t < time(5, 0):
            session = "ASIA_OPEN" if t >= time(18, 0) else "ASIA"
        elif t < time(9, 30):
            session = "LONDON"
        elif t < time(15, 0):
            session = "NY"
        else:
            session = "NY_CLOSE"

    tier_data = get_tier(setup, level_type, signal.instrument, session)

    return {
        "tier": tier_data["tier"],
        "win_rate": tier_data["wr"],
        "trades": tier_data["trades"],
        "tier_label": f"Tier {tier_data['tier']} -- {tier_data['wr']:.0f}% WR ({tier_data['trades']} trades)",
    }
