"""Predictor models — GradientBoost per instrument.

Phase 1: LightGBM classifier for direction prediction.
Target: 'up', 'down', 'neutral' based on next 5m bar.
One model per instrument (ES, NQ, GC have different dynamics).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Prediction:
    """A single 5-minute move prediction."""
    symbol: str
    timestamp: datetime
    predicted_direction: str  # "up", "down", "neutral"
    predicted_magnitude: float  # expected move as % of ATR (signed)
    confidence: float  # 0.0 to 1.0 (max class probability)
    features_used: dict[str, float] = field(default_factory=dict)
    model_version: str = "v001"
    probabilities: dict[str, float] = field(default_factory=dict)  # per-class probs


class BasePredictor(ABC):
    """Abstract predictor interface."""

    @abstractmethod
    def predict(self, features: dict[str, float]) -> Prediction | None:
        """Generate a prediction from features. Returns None if model not ready."""
        ...

    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict:
        """Train/retrain the model. Returns training metrics."""
        ...

    @abstractmethod
    def is_trained(self) -> bool:
        """Whether the model has been trained and is ready for predictions."""
        ...


class GradientBoostPredictor(BasePredictor):
    """LightGBM gradient boosting classifier for direction prediction.

    Target classes:
      - "up": next bar close > open + 0.25 * ATR
      - "down": next bar close < open - 0.25 * ATR
      - "neutral": otherwise

    One instance per instrument.
    """

    # Binary classification: down=0, up=1 (neutrals dropped during training)
    CLASS_MAP = {"down": 0, "up": 1}
    CLASS_NAMES = ["down", "up"]

    def __init__(self, symbol: str, model_version: str = "v001"):
        self.symbol = symbol
        self.model_version = model_version
        self._model = None
        self._feature_names: list[str] = []
        self._trained = False
        self._training_accuracy = 0.0
        self._feature_importances: dict[str, float] = {}

    def predict(self, features: dict[str, float]) -> Prediction | None:
        if not self._trained or self._model is None:
            return None

        try:
            # Build feature vector in correct order
            X = np.array([[features.get(f, 0.0) for f in self._feature_names]])

            proba = self._model.predict_proba(X)[0]
            pred_class = int(np.argmax(proba))
            direction = self.CLASS_NAMES[pred_class]
            confidence = float(proba[pred_class])

            # Binary: magnitude = up_prob - down_prob (range -1 to +1)
            magnitude = float(proba[1] - proba[0]) if len(proba) >= 2 else 0.0

            # Map to 3-class output for compatibility (neutral when confidence < 0.6)
            if confidence < 0.6:
                direction = "neutral"

            return Prediction(
                symbol=self.symbol,
                timestamp=datetime.now(),
                predicted_direction=direction,
                predicted_magnitude=magnitude,
                confidence=confidence,
                features_used=features,
                model_version=self.model_version,
                probabilities={
                    "down": float(proba[0]),
                    "up": float(proba[1]) if len(proba) >= 2 else 0.0,
                },
            )
        except Exception as e:
            logger.debug("Prediction failed for %s: %s", self.symbol, e)
            return None

    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict:
        """Train the model. y should be integer labels (0=down, 1=neutral, 2=up)."""
        try:
            import lightgbm as lgb

            self._feature_names = feature_names

            # Walk-forward split: train on first 70%, validate on last 30%
            split = int(len(X) * 0.7)
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]

            if len(X_train) < 100:
                logger.warning("%s: Only %d training samples — need at least 100", self.symbol, len(X_train))
                return {"error": "insufficient_data", "samples": len(X_train)}

            model = lgb.LGBMClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.05,
                num_leaves=12,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=0.5,
                reg_lambda=1.0,
                class_weight="balanced",
                verbose=-1,
                n_jobs=1,
            )

            model.fit(X_train, y_train)

            # Validation accuracy
            val_preds = model.predict(X_val)
            val_accuracy = float(np.mean(val_preds == y_val))
            train_accuracy = float(np.mean(model.predict(X_train) == y_train))

            # Feature importances
            importances = model.feature_importances_
            self._feature_importances = {
                name: float(imp) for name, imp in
                sorted(zip(feature_names, importances), key=lambda x: -x[1])
            }

            # Deploy if validation accuracy > 52% (above coin-flip for binary)
            if val_accuracy >= 0.52:
                self._model = model
                self._trained = True
                self._training_accuracy = val_accuracy
                self.model_version = f"v{int(self.model_version[1:]) + 1:03d}" if self.model_version.startswith("v") else "v001"
                logger.info("%s predictor trained: train=%.1f%% val=%.1f%% (%d samples)",
                           self.symbol, train_accuracy * 100, val_accuracy * 100, len(X))
            else:
                logger.warning("%s predictor accuracy too low (%.1f%%) — not deployed",
                              self.symbol, val_accuracy * 100)

            return {
                "symbol": self.symbol,
                "train_accuracy": round(train_accuracy, 4),
                "val_accuracy": round(val_accuracy, 4),
                "deployed": val_accuracy >= 0.55,
                "samples_train": len(X_train),
                "samples_val": len(X_val),
                "top_features": list(self._feature_importances.items())[:10],
                "model_version": self.model_version,
            }

        except Exception as e:
            logger.error("Training failed for %s: %s", self.symbol, e)
            return {"error": str(e)}

    def is_trained(self) -> bool:
        return self._trained and self._model is not None

    @property
    def feature_importances(self) -> dict[str, float]:
        return self._feature_importances

    def save(self, path: str) -> None:
        """Save model to disk."""
        import pickle
        with open(path, "wb") as f:
            pickle.dump({
                "model": self._model,
                "feature_names": self._feature_names,
                "symbol": self.symbol,
                "version": self.model_version,
                "accuracy": self._training_accuracy,
                "importances": self._feature_importances,
            }, f)

    def load(self, path: str) -> bool:
        """Load model from disk. Returns True on success."""
        try:
            import pickle
            with open(path, "rb") as f:
                data = pickle.load(f)
            self._model = data["model"]
            self._feature_names = data["feature_names"]
            self.model_version = data.get("version", "v001")
            self._training_accuracy = data.get("accuracy", 0)
            self._feature_importances = data.get("importances", {})
            self._trained = self._model is not None
            return True
        except Exception as e:
            logger.warning("Failed to load model from %s: %s", path, e)
            return False
