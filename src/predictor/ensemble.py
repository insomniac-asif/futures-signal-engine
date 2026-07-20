"""Ensemble predictor — combines multiple weak models into a strong one.

Five models vote with accuracy-weighted confidence:
1. GradientBoost (from existing predictor)
2. Momentum (last N bars direction)
3. Mean reversion (RSI + VWAP distance)
4. Volume divergence (price vs volume disagreement)
5. Markov direction (from Markov chain's most likely next state)

Each model's vote is weighted by rolling accuracy. Models below 50% get zero weight.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SubPrediction:
    """A single sub-model's prediction."""
    model_name: str
    direction: str  # "up", "down", "neutral"
    confidence: float  # 0.0 to 1.0


@dataclass
class EnsemblePrediction:
    """Combined prediction from all models."""
    direction: str  # "up", "down", "neutral"
    confidence: float
    model_votes: dict[str, SubPrediction] = field(default_factory=dict)
    active_models: int = 0
    total_models: int = 5


class RollingAccuracy:
    """Tracks rolling accuracy over a window of predictions."""

    def __init__(self, window: int = 50):
        self._results: deque[bool] = deque(maxlen=window)

    def update(self, correct: bool) -> None:
        self._results.append(correct)

    def get_accuracy(self) -> float:
        if len(self._results) < 5:
            return 0.5  # neutral until we have enough data
        return sum(self._results) / len(self._results)

    @property
    def count(self) -> int:
        return len(self._results)


class MomentumSubModel:
    """Last 3-5 bars direction predicts next. Simple but works in trends."""

    name = "momentum"

    def predict(self, features: dict[str, float]) -> SubPrediction:
        # Use recent returns
        returns = [features.get(f"return_{i}", 0) for i in range(1, 7)]
        up_count = sum(1 for r in returns if r > 0)
        down_count = sum(1 for r in returns if r < 0)

        if up_count >= 5:
            return SubPrediction("momentum", "up", 0.7)
        elif up_count >= 4:
            return SubPrediction("momentum", "up", 0.6)
        elif down_count >= 5:
            return SubPrediction("momentum", "down", 0.7)
        elif down_count >= 4:
            return SubPrediction("momentum", "down", 0.6)
        return SubPrediction("momentum", "neutral", 0.4)


class MeanReversionSubModel:
    """When RSI extreme + extended from VWAP, predict reversal."""

    name = "mean_reversion"

    def predict(self, features: dict[str, float]) -> SubPrediction:
        rsi = features.get("rsi_14", 50)
        vwap_dist = features.get("price_vs_vwap", 0)

        if rsi < 25 and vwap_dist < -1.5:
            return SubPrediction("mean_reversion", "up", 0.7)
        elif rsi < 30 and vwap_dist < -1.0:
            return SubPrediction("mean_reversion", "up", 0.55)
        elif rsi > 75 and vwap_dist > 1.5:
            return SubPrediction("mean_reversion", "down", 0.7)
        elif rsi > 70 and vwap_dist > 1.0:
            return SubPrediction("mean_reversion", "down", 0.55)
        return SubPrediction("mean_reversion", "neutral", 0.3)


class VolumeDivergenceSubModel:
    """Price up + volume down = weak move, predict reversal."""

    name = "volume_divergence"

    def predict(self, features: dict[str, float]) -> SubPrediction:
        price_dir_up = features.get("return_1", 0) > 0
        vol_slope = features.get("volume_slope", 0)
        vol_ratio = features.get("volume_ratio", 1.0)

        # Strong divergence: price moving but volume declining
        if price_dir_up and vol_slope < -0.3 and vol_ratio < 0.8:
            return SubPrediction("volume_divergence", "down", 0.6)
        elif not price_dir_up and vol_slope < -0.3 and vol_ratio < 0.8:
            return SubPrediction("volume_divergence", "up", 0.6)
        # Confirmation: price and volume agree
        elif price_dir_up and vol_slope > 0.2 and vol_ratio > 1.3:
            return SubPrediction("volume_divergence", "up", 0.6)
        elif not price_dir_up and vol_slope > 0.2 and vol_ratio > 1.3:
            return SubPrediction("volume_divergence", "down", 0.6)
        return SubPrediction("volume_divergence", "neutral", 0.3)


class MarkovDirectionSubModel:
    """Uses Markov chain's most likely next state for direction."""

    name = "markov"

    def predict(self, features: dict[str, float], markov_bias: dict | None = None) -> SubPrediction:
        if not markov_bias:
            return SubPrediction("markov", "neutral", 0.3)

        trend_dir = markov_bias.get("trend_direction", "NEUTRAL")
        confidence = markov_bias.get("confidence", 0.3)

        if trend_dir == "UP" and confidence > 0.3:
            return SubPrediction("markov", "up", min(0.8, confidence))
        elif trend_dir == "DOWN" and confidence > 0.3:
            return SubPrediction("markov", "down", min(0.8, confidence))
        return SubPrediction("markov", "neutral", 0.4)


class GradientBoostSubModel:
    """Wraps the existing GradientBoost predictor."""

    name = "gradient_boost"

    def predict(self, features: dict[str, float], gb_prediction=None) -> SubPrediction:
        if gb_prediction is None:
            return SubPrediction("gradient_boost", "neutral", 0.3)
        return SubPrediction(
            "gradient_boost",
            gb_prediction.predicted_direction,
            gb_prediction.confidence,
        )


class EnsemblePredictor:
    """Combines 5 models with accuracy-weighted voting."""

    def __init__(self):
        self._momentum = MomentumSubModel()
        self._mean_rev = MeanReversionSubModel()
        self._vol_div = VolumeDivergenceSubModel()
        self._markov = MarkovDirectionSubModel()
        self._gb = GradientBoostSubModel()

        self._accuracy: dict[str, RollingAccuracy] = {
            "momentum": RollingAccuracy(50),
            "mean_reversion": RollingAccuracy(50),
            "volume_divergence": RollingAccuracy(50),
            "markov": RollingAccuracy(50),
            "gradient_boost": RollingAccuracy(50),
        }
        self._last_predictions: dict[str, dict[str, SubPrediction]] = {}

    def predict(self, instrument: str, features: dict[str, float],
                markov_bias: dict | None = None,
                gb_prediction=None) -> EnsemblePrediction:
        """Generate ensemble prediction from all sub-models."""
        votes: dict[str, SubPrediction] = {}

        votes["momentum"] = self._momentum.predict(features)
        votes["mean_reversion"] = self._mean_rev.predict(features)
        votes["volume_divergence"] = self._vol_div.predict(features)
        votes["markov"] = self._markov.predict(features, markov_bias)
        votes["gradient_boost"] = self._gb.predict(features, gb_prediction)

        # Store for later scoring
        self._last_predictions[instrument] = votes

        # Weighted voting
        up_score = 0.0
        down_score = 0.0
        total_weight = 0.0
        active_count = 0

        for name, pred in votes.items():
            accuracy = self._accuracy[name].get_accuracy()
            weight = max(accuracy - 0.5, 0) * 2  # 50% = 0 weight, 75% = 0.5 weight

            if self._accuracy[name].count < 5:
                weight = 0.2  # small default weight until we have data

            if weight > 0:
                active_count += 1

            if pred.direction == "up":
                up_score += pred.confidence * weight
            elif pred.direction == "down":
                down_score += pred.confidence * weight

            total_weight += weight

        # Determine direction (need 20% margin to call)
        if total_weight == 0:
            return EnsemblePrediction("neutral", 0.3, votes, 0, 5)

        if up_score > down_score * 1.2:
            direction = "up"
            confidence = up_score / total_weight
        elif down_score > up_score * 1.2:
            direction = "down"
            confidence = down_score / total_weight
        else:
            direction = "neutral"
            confidence = 0.5

        return EnsemblePrediction(
            direction=direction,
            confidence=round(min(confidence, 0.95), 3),
            model_votes=votes,
            active_models=active_count,
            total_models=5,
        )

    def score_previous(self, instrument: str, actual_direction: str) -> None:
        """Score each sub-model's last prediction against actual outcome."""
        preds = self._last_predictions.get(instrument, {})
        for name, pred in preds.items():
            if name in self._accuracy:
                correct = pred.direction == actual_direction
                self._accuracy[name].update(correct)

    def get_model_accuracies(self) -> dict[str, dict]:
        """Get accuracy stats for each sub-model."""
        return {
            name: {
                "accuracy": round(tracker.get_accuracy(), 3),
                "predictions": tracker.count,
                "weight": round(max(tracker.get_accuracy() - 0.5, 0) * 2, 3),
            }
            for name, tracker in self._accuracy.items()
        }

    def get_vote_summary(self, instrument: str) -> str:
        """Plain English summary of model agreement."""
        preds = self._last_predictions.get(instrument, {})
        if not preds:
            return "No predictions yet."

        up = sum(1 for p in preds.values() if p.direction == "up")
        down = sum(1 for p in preds.values() if p.direction == "down")
        total = len(preds)

        agreeing = [p.model_name for p in preds.values() if p.direction in ("up", "down")]
        direction = "UP" if up > down else "DOWN" if down > up else "SPLIT"

        return f"{max(up, down)}/{total} models say {direction} ({', '.join(agreeing[:3])})"
