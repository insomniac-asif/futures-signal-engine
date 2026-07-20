"""Ensemble model for signal quality prediction.

Uses LightGBM (if >=1000 trades) or logistic regression (if <1000) to predict
trade outcome (win/loss) from signal features. 5-fold cross-validation.

Features:
  - Setup type (one-hot or label encoded)
  - Conviction score
  - R:R ratio
  - Session (NY_OPEN, LUNCH, AFTERNOON, PREMARKET, etc.)
  - Instrument (ES, NQ, GC)
  - Tier (S, A, B, C)
  - Confluence count
  - Time of day (hour)
  - Day of week

Output:
  - Win probability per trade
  - Feature importances
  - Out-of-fold CV AUC

Usage:
    from analysis.ensemble import SignalEnsemble
    ensemble = SignalEnsemble()
    ensemble.fit(trades_df)
    proba = ensemble.predict_proba(new_signals_df)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURES = [
    "setup_type_enc",
    "conviction_score",
    "rr",
    "session_enc",
    "instrument_enc",
    "tier_enc",
    "confluence_count",
    "hour",
    "day_of_week",
]

SETUP_TYPES = [
    "CONSOLIDATION_BREAKOUT", "DIVERGENCE", "EMA_PULLBACK", "EOD_CONTINUATION",
    "EXHAUSTION_REVERSAL", "FAILED_BREAKOUT", "FVG_REBALANCE", "LEVEL_BREAK",
    "LEVEL_REJECTION", "LIQUIDITY_SWEEP", "MOMENTUM_BURST", "MOMENTUM_SCALPING",
    "MULTI_CONVERGENCE", "OR_FAILURE", "ORB", "STACKED_CONFLUENCE",
    "VWAP_EMA_MAGNET", "VWAP_REVERSION",
]

SESSIONS = ["PREMARKET", "NY_OPEN", "LUNCH", "AFTERNOON", "CLOSE", "AFTER_HOURS"]
INSTRUMENTS = ["ES", "NQ", "GC"]
TIERS = ["S", "A", "B", "C", "BLOCKED"]


def _encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical features as integer ordinals."""
    out = df.copy()
    setup_map = {s: i for i, s in enumerate(SETUP_TYPES)}
    session_map = {s: i for i, s in enumerate(SESSIONS)}
    inst_map = {s: i for i, s in enumerate(INSTRUMENTS)}
    tier_map = {s: i for i, s in enumerate(TIERS)}

    out["setup_type_enc"] = out.get("setup_type", pd.Series()).map(setup_map).fillna(-1).astype(int)
    out["session_enc"] = out.get("session", pd.Series()).map(session_map).fillna(0).astype(int)
    out["instrument_enc"] = out.get("instrument", pd.Series()).map(inst_map).fillna(0).astype(int)
    out["tier_enc"] = out.get("tier", pd.Series()).map(tier_map).fillna(-1).astype(int)
    out["conviction_score"] = out.get("conviction_score", pd.Series()).fillna(2.5)
    out["rr"] = out.get("rr", pd.Series()).fillna(1.5)
    out["confluence_count"] = out.get("confluence_count", pd.Series()).fillna(1).astype(int)
    out["hour"] = out.get("hour", pd.Series()).fillna(12).astype(int)
    out["day_of_week"] = out.get("day_of_week", pd.Series()).fillna(2).astype(int)

    return out


@dataclass
class SignalEnsemble:
    """Gradient-boosted ensemble (LightGBM) or logistic regression for trade outcome.

    Automatically selects LightGBM when n_samples >= 1000, else logistic regression.
    Validates with 5-fold cross-validation and reports AUC + feature importance.
    """

    min_lgbm_samples: int = 1000
    n_folds: int = 5
    lgbm_params: dict[str, Any] = field(default_factory=lambda: {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 4,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    })

    _model: Any = field(default=None, init=False, repr=False)
    _feature_importance: pd.Series | None = field(default=None, init=False)
    _cv_auc: float = field(default=0.0, init=False)
    _cv_auc_std: float = field(default=0.0, init=False)
    _model_type: str = field(default="none", init=False)
    _n_train: int = field(default=0, init=False)

    def fit(self, trades_df: pd.DataFrame) -> "SignalEnsemble":
        """Fit the ensemble model on historical trade data.

        Args:
            trades_df: DataFrame with columns including 'won' (bool target)
                and feature columns: setup_type, conviction_score, rr,
                session, instrument, tier, confluence_count, timestamp (for hour/dow).

        Returns:
            self (for chaining)
        """
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score

        if trades_df.empty or "won" not in trades_df.columns:
            logger.warning("No trades data or missing 'won' column")
            return self

        df = trades_df.copy()

        # Extract time features from timestamp if present
        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            df["hour"] = ts.dt.hour.fillna(12).astype(int)
            df["day_of_week"] = ts.dt.dayofweek.fillna(2).astype(int)
        else:
            df["hour"] = 12
            df["day_of_week"] = 2

        df = _encode_features(df)

        X = df[FEATURES].values.astype(float)
        y = df["won"].astype(int).values

        self._n_train = len(y)

        use_lgbm = self._n_train >= self.min_lgbm_samples
        try:
            if use_lgbm:
                from lightgbm import LGBMClassifier
                model_cls = LGBMClassifier(**self.lgbm_params)
                self._model_type = "lightgbm"
            else:
                from sklearn.linear_model import LogisticRegression
                from sklearn.preprocessing import StandardScaler
                from sklearn.pipeline import Pipeline
                model_cls = Pipeline([
                    ("scaler", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=500, random_state=42, C=1.0)),
                ])
                self._model_type = "logistic_regression"
        except ImportError as e:
            logger.warning(f"Model import failed: {e}. Falling back to logistic regression.")
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            model_cls = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(max_iter=500, random_state=42)),
            ])
            self._model_type = "logistic_regression"

        # Cross-validation
        cv = StratifiedKFold(n_splits=min(self.n_folds, int(y.sum()), int((1-y).sum())),
                             shuffle=True, random_state=42)
        aucs = []
        for train_idx, val_idx in cv.split(X, y):
            import copy
            m = copy.deepcopy(model_cls)
            m.fit(X[train_idx], y[train_idx])
            if hasattr(m, "predict_proba"):
                proba = m.predict_proba(X[val_idx])[:, 1]
            else:
                proba = m.decision_function(X[val_idx])
            try:
                auc = roc_auc_score(y[val_idx], proba)
                aucs.append(auc)
            except Exception:
                pass

        self._cv_auc = float(np.mean(aucs)) if aucs else 0.0
        self._cv_auc_std = float(np.std(aucs)) if aucs else 0.0

        # Fit final model on all data
        self._model = model_cls
        self._model.fit(X, y)

        # Feature importance
        if self._model_type == "lightgbm":
            self._feature_importance = pd.Series(
                self._model.feature_importances_,
                index=FEATURES,
                name="importance",
            ).sort_values(ascending=False)
        elif hasattr(self._model, "named_steps"):
            lr = self._model.named_steps.get("lr")
            if lr is not None and hasattr(lr, "coef_"):
                self._feature_importance = pd.Series(
                    np.abs(lr.coef_[0]),
                    index=FEATURES,
                    name="importance",
                ).sort_values(ascending=False)

        logger.info(f"Ensemble ({self._model_type}) fitted: CV AUC = {self._cv_auc:.3f} ± {self._cv_auc_std:.3f}")
        return self

    def predict_proba(self, signals_df: pd.DataFrame) -> np.ndarray:
        """Predict win probability for new signals.

        Args:
            signals_df: DataFrame with signal features (same columns as training).

        Returns:
            Array of win probabilities, shape (n_signals,).
        """
        if self._model is None:
            return np.full(len(signals_df), 0.5)

        df = signals_df.copy()
        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
            df["hour"] = ts.dt.hour.fillna(12).astype(int)
            df["day_of_week"] = ts.dt.dayofweek.fillna(2).astype(int)
        else:
            df["hour"] = 12
            df["day_of_week"] = 2

        df = _encode_features(df)
        X = df[FEATURES].values.astype(float)

        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)[:, 1]
        return self._model.decision_function(X)

    def format_report(self) -> str:
        """Return markdown summary of ensemble model performance."""
        lines = [
            "## Ensemble Model Report",
            "",
            f"**Model type:** {self._model_type}",
            f"**Training samples:** {self._n_train}",
            f"**CV AUC:** {self._cv_auc:.3f} ± {self._cv_auc_std:.3f}",
            "",
        ]

        if self._feature_importance is not None:
            lines.append("### Feature Importances")
            lines.append("")
            for feat, imp in self._feature_importance.items():
                bar = "█" * int(imp / max(self._feature_importance) * 20)
                lines.append(f"- `{feat}`: {imp:.1f} {bar}")

        return "\n".join(lines)
