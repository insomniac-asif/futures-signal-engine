"""Signal scoring model — combines 6 dimension scores into a conviction score.

Conviction Score = sum(dimension * weight) * 5
Range: 0.0 to 5.0
Threshold: Only surface signals with score >= 3.0

Dimensions and weights:
  Pattern Quality     20%
  Level Confluence    20%
  Volume Confirmation 15%
  Context Alignment   20%
  Risk/Reward         10%
  MTF Confluence      15%
"""

from __future__ import annotations

from src.config import ScoringWeights
from src.signals.models import Signal


DIMENSION_KEYS = [
    "pattern_quality",
    "level_confluence",
    "volume_confirmation",
    "context_alignment",
    "risk_reward",
    "mtf_confluence",
]


def score_signal(signal: Signal, weights: ScoringWeights) -> float:
    """Calculate the conviction score for a signal.

    Args:
        signal: Signal with score_breakdown dict populated.
        weights: Scoring dimension weights from config.

    Returns:
        Conviction score (0.0 to 5.0).
    """
    breakdown = signal.score_breakdown
    if not breakdown:
        return 0.0

    weight_map = {
        "pattern_quality": weights.pattern_quality,
        "level_confluence": weights.level_confluence,
        "volume_confirmation": weights.volume_confirmation,
        "context_alignment": weights.context_alignment,
        "risk_reward": weights.risk_reward,
        "mtf_confluence": weights.mtf_confluence,
    }

    weighted_sum = 0.0
    for key in DIMENSION_KEYS:
        dim_score = breakdown.get(key, 0.0)
        dim_score = max(0.0, min(1.0, dim_score))
        weighted_sum += dim_score * weight_map.get(key, 0.0)

    return weighted_sum * 5.0


def apply_scores(signals: list[Signal], weights: ScoringWeights) -> list[Signal]:
    """Apply conviction scores to a list of signals.

    Args:
        signals: List of Signal objects with score_breakdown populated.
        weights: Scoring dimension weights from config.

    Returns:
        Same list with conviction_score set on each signal.
    """
    for signal in signals:
        signal.conviction_score = score_signal(signal, weights)
    return signals


def filter_by_conviction(
    signals: list[Signal],
    min_conviction: float = 3.0,
) -> list[Signal]:
    """Filter signals below the minimum conviction threshold.

    Args:
        signals: List of scored Signal objects.
        min_conviction: Minimum score to keep.

    Returns:
        Filtered list of signals with conviction >= threshold.
    """
    return [s for s in signals if s.conviction_score >= min_conviction]
