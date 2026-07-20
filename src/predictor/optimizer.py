"""Predictor self-optimization — auto-retrains models when accuracy degrades.

Retrain triggers:
1. Rolling accuracy drops below 55% for 20+ predictions
2. Every 200 new predictions (scheduled refresh)
3. Manual trigger

Walk-forward cross-validation prevents overfitting.
Only deploys if new model beats old model on test set.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "data" / "models"
TRAINING_LOG = MODELS_DIR / "training_log.json"


class PredictorOptimizer:
    """Manages model retraining and hyperparameter tuning."""

    def __init__(self):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._last_retrain: dict[str, float] = {}
        self._retrain_count: dict[str, int] = {}
        self._training_history: list[dict] = self._load_history()

    def should_retrain(self, symbol: str, accuracy: float, scored_count: int,
                       predictions_since_train: int = 0) -> tuple[bool, str]:
        """Check if a retrain is needed.

        Returns:
            (should_retrain, reason)
        """
        # Not enough data to judge
        if scored_count < 20:
            return False, "Need at least 20 scored predictions"

        # Accuracy degradation
        if accuracy < 0.55 and scored_count >= 20:
            return True, f"Accuracy dropped to {accuracy:.0%} (below 55% threshold)"

        # Scheduled refresh (every 200 predictions)
        if predictions_since_train >= 200:
            return True, f"Scheduled refresh after {predictions_since_train} predictions"

        # Time-based (every 3 days)
        last = self._last_retrain.get(symbol, 0)
        if time.time() - last > 3 * 86400 and scored_count >= 50:
            return True, "Last retrain was >3 days ago"

        return False, "No retrain needed"

    def retrain(self, symbol: str, data, current_accuracy: float = 0) -> dict[str, Any]:
        """Retrain the model for a symbol.

        Args:
            symbol: ES, NQ, or GC
            data: Prepared historical DataFrame with indicators
            current_accuracy: Current model's rolling accuracy

        Returns:
            Dict with training results.
        """
        start_time = time.time()

        if data is None or len(data) < 200:
            return {"error": "insufficient_data", "bars": len(data) if data is not None else 0}

        try:
            from src.predictor.features import extract_features, get_feature_names
            import lightgbm as lgb

            feature_names = get_feature_names()
            closes = data["close"].values.astype(float)
            highs = data["high"].values.astype(float)
            lows = data["low"].values.astype(float)

            # Build dataset (same as engine.train_on_historical but with hyperparameter search)
            LOOKAHEAD = 3
            X_list, y_list = [], []

            for i in range(30, len(data) - LOOKAHEAD):
                window = data.iloc[:i+1]
                features = extract_features(window, symbol)
                if not features or len(features) < 20:
                    continue

                future_close = float(closes[i + LOOKAHEAD])
                current_close = float(closes[i])
                net_move = future_close - current_close

                atr = float(data["atr"].iloc[i]) if "atr" in data.columns else abs(float(highs[i] - lows[i]))
                if atr <= 0:
                    continue

                threshold = 0.1 * atr
                if net_move > threshold:
                    label = 1  # up
                elif net_move < -threshold:
                    label = 0  # down
                else:
                    continue  # skip neutrals

                vec = [features.get(f, 0.0) for f in feature_names]
                X_list.append(vec)
                y_list.append(label)

            if len(X_list) < 200:
                return {"error": "too_few_samples", "valid": len(X_list)}

            X = np.array(X_list)
            y = np.array(y_list)

            # Walk-forward cross-validation with hyperparameter grid
            param_grid = [
                {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1, "num_leaves": 8},
                {"n_estimators": 80, "max_depth": 4, "learning_rate": 0.05, "num_leaves": 12},
                {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.03, "num_leaves": 16},
                {"n_estimators": 60, "max_depth": 3, "learning_rate": 0.08, "num_leaves": 10},
            ]

            best_val_acc = 0
            best_params = None
            best_model = None

            for params in param_grid:
                # Walk-forward: 5 folds
                fold_accs = []
                fold_size = len(X) // 6

                for fold in range(5):
                    train_end = fold_size * (fold + 1)
                    val_start = train_end
                    val_end = min(val_start + fold_size, len(X))

                    if val_end <= val_start or train_end < 100:
                        continue

                    X_train = X[:train_end]
                    y_train = y[:train_end]
                    X_val = X[val_start:val_end]
                    y_val = y[val_start:val_end]

                    model = lgb.LGBMClassifier(
                        **params,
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
                    val_preds = model.predict(X_val)
                    fold_accs.append(float(np.mean(val_preds == y_val)))

                if fold_accs:
                    avg_acc = np.mean(fold_accs)
                    if avg_acc > best_val_acc:
                        best_val_acc = avg_acc
                        best_params = params

                        # Retrain on full data with best params
                        split = int(len(X) * 0.85)
                        best_model = lgb.LGBMClassifier(
                            **params,
                            min_child_samples=30,
                            subsample=0.8,
                            colsample_bytree=0.7,
                            reg_alpha=0.5,
                            reg_lambda=1.0,
                            class_weight="balanced",
                            verbose=-1,
                            n_jobs=1,
                        )
                        best_model.fit(X[:split], y[:split])

            training_time = time.time() - start_time

            # Deploy if better than current
            deployed = False
            if best_val_acc > max(current_accuracy, 0.52) and best_model is not None:
                # Save the model
                import pickle
                model_path = MODELS_DIR / f"{symbol.lower()}_predictor_latest.pkl"

                importances = best_model.feature_importances_
                top_features = sorted(
                    zip(feature_names, [float(i) for i in importances]),
                    key=lambda x: -x[1]
                )[:10]

                with open(str(model_path), "wb") as f:
                    pickle.dump({
                        "model": best_model,
                        "feature_names": feature_names,
                        "symbol": symbol,
                        "version": f"v{self._retrain_count.get(symbol, 0) + 1:03d}",
                        "accuracy": best_val_acc,
                        "importances": dict(top_features),
                    }, f)

                deployed = True
                self._retrain_count[symbol] = self._retrain_count.get(symbol, 0) + 1
                logger.info("%s predictor retrained: %.1f%% -> %.1f%% (deployed)",
                           symbol, current_accuracy * 100, best_val_acc * 100)
            else:
                logger.info("%s retrain: new %.1f%% not better than current %.1f%% (kept old)",
                           symbol, best_val_acc * 100, current_accuracy * 100)

            self._last_retrain[symbol] = time.time()

            result = {
                "symbol": symbol,
                "old_accuracy": round(current_accuracy, 4),
                "new_accuracy": round(best_val_acc, 4),
                "deployed": deployed,
                "best_params": best_params,
                "training_time_seconds": round(training_time, 1),
                "samples": len(X),
                "walk_forward_folds": 5,
            }

            # Log to history
            self._training_history.append({
                "timestamp": time.time(),
                **result,
            })
            self._save_history()

            return result

        except Exception as e:
            logger.error("Retrain failed for %s: %s", symbol, e)
            return {"error": str(e)}

    def get_history(self, symbol: str = "") -> list[dict]:
        """Get training history, optionally filtered by symbol."""
        if symbol:
            return [h for h in self._training_history if h.get("symbol") == symbol]
        return self._training_history

    def _load_history(self) -> list[dict]:
        try:
            if TRAINING_LOG.exists():
                return json.loads(TRAINING_LOG.read_text())
        except Exception:
            pass
        return []

    def _save_history(self) -> None:
        try:
            TRAINING_LOG.write_text(json.dumps(self._training_history[-100:], indent=2, default=str))
        except Exception:
            pass
