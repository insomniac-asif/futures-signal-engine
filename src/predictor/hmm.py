"""Hidden Markov Model for volatility regime detection.

Hidden states: LOW_VOL, NORMAL_VOL, HIGH_VOL, EXTREME_VOL

Detects regime shifts BEFORE ATR catches up by using multiple observations.
Output: dynamic adjustments for stops, targets, and position size.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class VolatilityHMM:
    """HMM for volatility regime detection and prediction."""

    STATE_NAMES = ["LOW_VOL", "NORMAL_VOL", "HIGH_VOL", "EXTREME_VOL"]

    # Adjustments per regime
    REGIME_ADJUSTMENTS = {
        "LOW_VOL": {
            "stop_multiplier": 0.8,    # tighter stops
            "target_multiplier": 0.7,   # tighter targets
            "size_multiplier": 1.2,     # can size up (less noise)
            "min_rr": 1.5,
        },
        "NORMAL_VOL": {
            "stop_multiplier": 1.0,
            "target_multiplier": 1.0,
            "size_multiplier": 1.0,
            "min_rr": 1.5,
        },
        "HIGH_VOL": {
            "stop_multiplier": 1.3,     # wider stops
            "target_multiplier": 1.5,    # wider targets (bigger moves)
            "size_multiplier": 0.7,      # reduce size
            "min_rr": 2.0,
        },
        "EXTREME_VOL": {
            "stop_multiplier": 1.5,
            "target_multiplier": 2.0,
            "size_multiplier": 0.5,      # half size
            "min_rr": 2.5,
        },
    }

    def __init__(self):
        self._model = None
        self._fitted: dict[str, bool] = {}
        self._current_state: dict[str, str] = {}
        self._state_duration: dict[str, int] = {}
        self._state_probs: dict[str, list[float]] = {}

    def fit(self, df, instrument: str) -> dict:
        """Fit HMM on historical OHLCV data.

        Uses 4 observable features per bar:
        1. ATR ratio (current / 20-bar avg)
        2. Volume ratio (current / 20-bar avg)
        3. Bar range / ATR
        4. Absolute return / ATR
        """
        if df is None or len(df) < 100:
            return {"error": "insufficient_data"}

        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            logger.warning("hmmlearn not installed — HMM disabled")
            return {"error": "hmmlearn_not_installed"}

        try:
            close = df["close"].values.astype(float)
            high = df["high"].values.astype(float)
            low = df["low"].values.astype(float)
            volume = df["volume"].values.astype(float) if "volume" in df.columns else np.ones(len(df))

            # Build observation matrix
            observations = []
            for i in range(20, len(df)):
                # ATR
                tr = np.maximum(
                    high[i-13:i+1] - low[i-13:i+1],
                    np.maximum(np.abs(high[i-13:i+1] - close[i-14:i]), np.abs(low[i-13:i+1] - close[i-14:i]))
                )
                atr = np.mean(tr)
                atr_20 = np.mean([
                    np.mean(np.maximum(high[max(0,j-13):j+1] - low[max(0,j-13):j+1], 0.001))
                    for j in range(max(20, i-19), i+1)
                ]) if i >= 40 else atr

                atr_ratio = atr / max(atr_20, 0.001)

                # Volume
                vol_avg = np.mean(volume[max(0,i-19):i+1]) if np.any(volume > 0) else 1.0
                vol_ratio = volume[i] / max(vol_avg, 0.001) if vol_avg > 0 else 1.0

                # Bar range
                bar_range = high[i] - low[i]
                range_atr = bar_range / max(atr, 0.001)

                # Absolute return
                ret = abs(close[i] - close[i-1]) / max(atr, 0.001) if i > 0 else 0

                observations.append([atr_ratio, vol_ratio, range_atr, ret])

            if len(observations) < 100:
                return {"error": "too_few_observations"}

            X = np.array(observations)

            # Replace inf/nan
            X = np.nan_to_num(X, nan=1.0, posinf=3.0, neginf=0.1)
            # Clip extreme values
            X = np.clip(X, 0.01, 5.0)

            # Fit HMM
            model = GaussianHMM(
                n_components=4,
                covariance_type="diag",
                n_iter=50,
                random_state=42,
            )
            model.fit(X)

            self._model = model
            self._fitted[instrument] = True

            # Get current state
            states = model.predict(X)
            current_state_idx = int(states[-1])

            # Map states to names by mean ATR ratio (lowest = LOW_VOL)
            means = model.means_[:, 0]  # ATR ratio means
            state_order = np.argsort(means)
            state_map = {int(state_order[i]): self.STATE_NAMES[i] for i in range(4)}

            self._current_state[instrument] = state_map.get(current_state_idx, "NORMAL_VOL")

            # Count duration in current state
            duration = 0
            for s in reversed(states):
                if int(s) == current_state_idx:
                    duration += 1
                else:
                    break
            self._state_duration[instrument] = duration

            # Transition probabilities for prediction
            self._state_probs[instrument] = [float(p) for p in model.transmat_[current_state_idx]]

            # State distribution
            state_dist = {}
            for s in states:
                name = state_map.get(int(s), f"state_{s}")
                state_dist[name] = state_dist.get(name, 0) + 1
            total = len(states)
            state_dist = {k: round(v/total*100, 1) for k, v in state_dist.items()}

            return {
                "instrument": instrument,
                "current_state": self._current_state[instrument],
                "state_duration": duration,
                "state_distribution": state_dist,
                "observations": len(observations),
            }

        except Exception as e:
            logger.warning("HMM fit failed for %s: %s", instrument, e)
            return {"error": str(e)}

    def get_current_regime(self, instrument: str) -> dict[str, Any]:
        """Get current vol regime and adjustments."""
        state = self._current_state.get(instrument, "NORMAL_VOL")
        duration = self._state_duration.get(instrument, 0)
        adjustments = self.REGIME_ADJUSTMENTS.get(state, self.REGIME_ADJUSTMENTS["NORMAL_VOL"])

        return {
            "state": state,
            "duration": duration,
            "adjustment": adjustments,
            "explanation": self._explain(state, duration, adjustments),
        }

    def _explain(self, state: str, duration: int, adj: dict) -> str:
        if state == "LOW_VOL":
            return f"Low volatility for {duration} bars. Tighter stops/targets, can size up slightly."
        elif state == "HIGH_VOL":
            return f"High volatility for {duration} bars. Wider stops (+30%), reduce size to 70%."
        elif state == "EXTREME_VOL":
            return f"Extreme volatility for {duration} bars. Half position size, wider stops (+50%)."
        return f"Normal volatility. Standard parameters."

    def is_fitted(self, instrument: str) -> bool:
        return self._fitted.get(instrument, False)
