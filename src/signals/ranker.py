"""Cross-instrument signal ranking — picks the best setup across all instruments NOW.

Given signals from multiple instruments and setups, ranks them by:
1. Conviction score (primary sort)
2. Risk/reward ratio (tiebreaker)
3. Instrument priority (ES/NQ preferred over GC for beginners)
"""

from __future__ import annotations

from src.signals.models import Signal


# Instrument priority: lower = higher priority
INSTRUMENT_PRIORITY = {
    "ES": 0,
    "NQ": 1,
    "GC": 2,
    "SI": 3,
}


def rank_signals(
    signals: list[Signal],
    min_conviction: float = 3.0,
    max_results: int | None = None,
) -> list[Signal]:
    """Rank signals across all instruments and return the best ones.

    Args:
        signals: List of scored Signal objects from multiple instruments/setups.
        min_conviction: Minimum conviction score to include.
        max_results: Maximum number of signals to return. None = no limit.

    Returns:
        Sorted list of top signals, best first.
    """
    qualified = [s for s in signals if s.conviction_score >= min_conviction]

    qualified.sort(
        key=lambda s: (
            -s.conviction_score,
            -s.risk_reward,
            INSTRUMENT_PRIORITY.get(s.instrument, 99),
        )
    )

    return qualified[:max_results] if max_results else qualified


def best_signal(
    signals: list[Signal],
    min_conviction: float = 3.0,
) -> Signal | None:
    """Return the single best signal across all instruments.

    Args:
        signals: List of scored Signal objects.
        min_conviction: Minimum conviction score.

    Returns:
        Best signal, or None if no signals meet the threshold.
    """
    ranked = rank_signals(signals, min_conviction, max_results=1)
    return ranked[0] if ranked else None


def signals_by_instrument(
    signals: list[Signal],
    min_conviction: float = 3.0,
) -> dict[str, list[Signal]]:
    """Group and rank signals by instrument.

    Args:
        signals: List of scored Signal objects.
        min_conviction: Minimum conviction score.

    Returns:
        Dict mapping instrument symbol to ranked signals for that instrument.
    """
    result: dict[str, list[Signal]] = {}
    for s in signals:
        if s.conviction_score >= min_conviction:
            result.setdefault(s.instrument, []).append(s)

    for inst in result:
        result[inst].sort(key=lambda s: -s.conviction_score)

    return result
