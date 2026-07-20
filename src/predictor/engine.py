"""PredictorEngine — orchestrates feature extraction, prediction, and scoring.

Main interface for TheBrain. Called every scan cycle.

Lifecycle:
1. On startup: load latest trained model per symbol
2. Every 5 minutes (on bar close):
   a. Extract features
   b. Generate prediction
   c. Log prediction
   d. Score previous prediction
   e. Update accuracy
3. Expose current prediction for brain scoring
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

from src.predictor.features import extract_features, get_feature_names
from src.predictor.models import GradientBoostPredictor, Prediction
from src.predictor.store import PredictionStore

try:
    from src.predictor.ensemble import EnsemblePredictor, EnsemblePrediction
    _ENSEMBLE_AVAILABLE = True
except ImportError:
    _ENSEMBLE_AVAILABLE = False

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "data" / "models"

RELEVANCE_THRESHOLD = 0.66  # 66% accuracy required to be active in scoring


class PredictorEngine:
    """Main predictor interface for TheBrain."""

    def __init__(self):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._predictors: dict[str, GradientBoostPredictor] = {}
        self._store = PredictionStore()
        self._last_predictions: dict[str, Prediction] = {}
        self._last_features: dict[str, dict] = {}
        self._last_prediction_time: dict[str, str] = {}
        self._ensemble: EnsemblePredictor | None = None
        self._last_ensemble: dict[str, EnsemblePrediction] = {}

        if _ENSEMBLE_AVAILABLE:
            self._ensemble = EnsemblePredictor()
            logger.info("Ensemble predictor initialized (5 sub-models)")

        # Load saved models
        for symbol in ["ES", "NQ", "GC"]:
            predictor = GradientBoostPredictor(symbol)
            model_path = MODELS_DIR / f"{symbol.lower()}_predictor_latest.pkl"
            if model_path.exists():
                if predictor.load(str(model_path)):
                    logger.info("Loaded predictor for %s (%s)", symbol, predictor.model_version)
            self._predictors[symbol] = predictor

    def predict(self, symbol: str, data: pd.DataFrame) -> Prediction | None:
        """Generate prediction for the next 5m bar.

        Args:
            symbol: ES, NQ, or GC
            data: Prepared DataFrame with OHLCV + indicators

        Returns:
            Prediction object, or None if model not ready/relevant
        """
        predictor = self._predictors.get(symbol)
        if not predictor or not predictor.is_trained():
            return None

        features = extract_features(data, symbol)
        if not features:
            return None

        prediction = predictor.predict(features)
        if prediction is None:
            return None

        # Store
        ts = datetime.now(ET).isoformat()
        self._last_predictions[symbol] = prediction
        self._last_features[symbol] = features
        self._last_prediction_time[symbol] = ts

        # Run ensemble prediction alongside GB
        if self._ensemble is not None and features:
            try:
                markov_bias = self._get_markov_bias(symbol)
                ens_pred = self._ensemble.predict(symbol, features, markov_bias, prediction)
                self._last_ensemble[symbol] = ens_pred
            except Exception:
                logger.debug("Ensemble prediction failed for %s", symbol, exc_info=True)

        # Log to DB
        self._store.log_prediction(
            symbol=symbol,
            timestamp=ts,
            predicted_direction=prediction.predicted_direction,
            predicted_magnitude=prediction.predicted_magnitude,
            confidence=prediction.confidence,
            model_version=prediction.model_version,
        )

        return prediction

    def score_previous(self, symbol: str, data: pd.DataFrame) -> None:
        """Score the previous prediction against actual outcome.

        Call this after the predicted bar has closed.
        """
        last_ts = self._last_prediction_time.get(symbol)
        if not last_ts:
            return

        if data is None or len(data) < 2:
            return

        try:
            # The "actual" bar is the last completed bar
            last_bar = data.iloc[-1]
            prev_bar = data.iloc[-2]

            atr = float(data["atr"].iloc[-1]) if "atr" in data.columns else abs(float(last_bar["high"] - last_bar["low"]))
            if atr <= 0:
                atr = 1.0

            # Use 3-bar net move for consistency with training
            if len(data) >= 4:
                bar_move = float(data.iloc[-1]["close"] - data.iloc[-4]["close"])
            else:
                bar_move = float(last_bar["close"] - last_bar["open"])

            # Binary: up or down (neutral maps to whatever is closer)
            actual_direction = "up" if bar_move > 0 else "down"

            actual_magnitude = bar_move / atr if atr > 0 else 0.0

            self._store.update_outcome(symbol, last_ts, actual_direction, actual_magnitude)

            # Score ensemble sub-models too
            if self._ensemble is not None:
                try:
                    self._ensemble.score_previous(symbol, actual_direction)
                except Exception:
                    pass

        except Exception as e:
            logger.debug("Failed to score prediction for %s: %s", symbol, e)

    def get_prediction(self, symbol: str) -> Prediction | None:
        """Get the latest prediction for a symbol."""
        return self._last_predictions.get(symbol)

    def get_ensemble_prediction(self, symbol: str) -> EnsemblePrediction | None:
        """Get the latest ensemble prediction for a symbol."""
        return self._last_ensemble.get(symbol)

    def _get_markov_bias(self, symbol: str) -> dict | None:
        """Get Markov bias if available (for ensemble sub-model)."""
        try:
            from src.predictor.markov import MarkovRegimeModel
            markov = MarkovRegimeModel()
            return markov.get_strategy_bias(symbol)
        except Exception:
            return None

    def is_relevant(self, symbol: str) -> bool:
        """Is the predictor accurate enough to use in scoring?

        Requires >= 66% accuracy over last 50 predictions.
        Returns False if not enough predictions to judge.
        """
        scored = self._store.get_scored_count(symbol)
        if scored < 20:  # need at least 20 scored predictions
            return False
        accuracy = self._store.get_rolling_accuracy(symbol)
        return accuracy >= RELEVANCE_THRESHOLD

    def get_accuracy(self, symbol: str) -> float:
        """Current rolling accuracy for a symbol."""
        return self._store.get_rolling_accuracy(symbol)

    def get_status(self) -> dict[str, dict]:
        """Full status for dashboard display."""
        status = {}
        for symbol in ["ES", "NQ", "GC"]:
            predictor = self._predictors.get(symbol)
            pred = self._last_predictions.get(symbol)
            accuracy = self.get_accuracy(symbol)

            ens = self._last_ensemble.get(symbol)
            status[symbol] = {
                "trained": predictor.is_trained() if predictor else False,
                "model_version": predictor.model_version if predictor else "none",
                "accuracy": round(accuracy * 100, 1),
                "relevant": self.is_relevant(symbol),
                "total_predictions": self._store.get_total_predictions(symbol),
                "scored_predictions": self._store.get_scored_count(symbol),
                "latest_prediction": {
                    "direction": pred.predicted_direction if pred else "none",
                    "confidence": round(pred.confidence, 2) if pred else 0,
                    "magnitude": round(pred.predicted_magnitude, 3) if pred else 0,
                } if pred else None,
                "ensemble": {
                    "direction": ens.direction if ens else "none",
                    "confidence": round(ens.confidence, 2) if ens else 0,
                    "active_models": ens.active_models if ens else 0,
                } if ens else None,
            }

        if self._ensemble:
            status["ensemble_accuracies"] = self._ensemble.get_model_accuracies()

        return status

    def train_on_historical(self, symbol: str, data: pd.DataFrame) -> dict:
        """Train model on historical data.

        Args:
            symbol: ES, NQ, or GC
            data: Historical 5m OHLCV DataFrame with indicators

        Returns:
            Training results dict
        """
        if data is None or len(data) < 100:
            return {"error": "insufficient_data", "bars": len(data) if data is not None else 0}

        feature_names = get_feature_names()

        # Build feature matrix and labels
        X_list = []
        y_list = []

        # Need ATR for label threshold
        closes = data["close"].values.astype(float)
        highs = data["high"].values.astype(float)
        lows = data["low"].values.astype(float)

        # Predict net move over next 3 bars (15-min horizon) for better S/N
        LOOKAHEAD = 3

        for i in range(30, len(data) - LOOKAHEAD):
            # Features from data up to bar i
            window = data.iloc[:i+1]
            features = extract_features(window, symbol)
            if not features or len(features) < 20:
                continue

            # Label: net direction over next LOOKAHEAD bars
            future_close = float(closes[i + LOOKAHEAD])
            current_close = float(closes[i])
            net_move = future_close - current_close

            # ATR at bar i for threshold
            atr = float(data["atr"].iloc[i]) if "atr" in data.columns else abs(float(highs[i] - lows[i]))
            if atr <= 0:
                atr = float(np.mean(highs[max(0,i-14):i+1] - lows[max(0,i-14):i+1]))
            if atr <= 0:
                continue

            # Binary classification: drop neutrals (small moves are noise)
            threshold = 0.1 * atr
            if net_move > threshold:
                label = 1  # up
            elif net_move < -threshold:
                label = 0  # down
            else:
                continue  # skip neutral bars — they're noise

            # Build feature vector
            vec = [features.get(f, 0.0) for f in feature_names]
            X_list.append(vec)
            y_list.append(label)

        if len(X_list) < 100:
            return {"error": "too_few_valid_samples", "valid": len(X_list), "total_bars": len(data)}

        X = np.array(X_list)
        y = np.array(y_list)

        # Log class distribution
        unique, counts = np.unique(y, return_counts=True)
        class_names = ["down", "up"]  # binary: 0=down, 1=up
        dist = {class_names[int(u)] if int(u) < len(class_names) else f"class_{u}": int(c) for u, c in zip(unique, counts)}
        logger.info("%s training data: %d samples, distribution: %s", symbol, len(X), dist)

        # Train
        predictor = self._predictors.get(symbol)
        if not predictor:
            predictor = GradientBoostPredictor(symbol)
            self._predictors[symbol] = predictor

        result = predictor.train(X, y, feature_names)

        # Save model if deployed
        if result.get("deployed"):
            model_path = MODELS_DIR / f"{symbol.lower()}_predictor_latest.pkl"
            predictor.save(str(model_path))
            logger.info("Saved predictor for %s to %s", symbol, model_path)

        result["class_distribution"] = dist
        return result
