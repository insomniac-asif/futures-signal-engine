"""Markov chain / Hidden Markov Model regime detection.

Uses hmmlearn GaussianHMM (3 states: Trending / MeanReverting / Volatile)
trained on rolling returns + volatility features.

States are labeled by their characteristic statistics after fitting:
  - Low vol + high autocorrelation → TRENDING
  - Low vol + low/negative autocorrelation → MEAN_REVERTING
  - High vol + any autocorrelation → VOLATILE

Usage:
    from analysis.markov import RegimeHMM
    model = RegimeHMM(n_states=3)
    model.fit(price_series)
    states = model.predict(price_series)
    print(model.transition_matrix())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STATE_LABELS = ["TRENDING", "MEAN_REVERTING", "VOLATILE"]


@dataclass
class RegimeHMM:
    """3-state Gaussian HMM for market regime detection.

    Features per bar:
      - 5-bar log return
      - 20-bar rolling volatility (std of 5-bar returns)
      - 10-bar autocorrelation of 5-bar returns (lag-1)
    """

    n_states: int = 3
    n_iter: int = 200
    covariance_type: str = "diag"  # "diag" is fastest and works well here
    _model: Any = field(default=None, init=False, repr=False)
    _state_map: dict[int, str] = field(default_factory=dict, init=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    def _build_features(self, prices: pd.Series) -> np.ndarray:
        """Build feature matrix from price series."""
        log_ret = np.log(prices / prices.shift(1))
        vol = log_ret.rolling(20).std()
        autocorr = log_ret.rolling(10).apply(
            lambda x: pd.Series(x).autocorr(lag=1) if len(x) >= 3 else 0.0,
            raw=False,
        )
        features = pd.DataFrame({
            "log_ret": log_ret,
            "vol": vol,
            "autocorr": autocorr,
        }).dropna()
        return features.values

    def fit(self, prices: pd.Series) -> "RegimeHMM":
        """Fit the HMM to historical price data.

        Args:
            prices: Close price series with DatetimeIndex.
        """
        try:
            from hmmlearn import hmm
        except ImportError:
            logger.warning("hmmlearn not installed. pip install hmmlearn")
            return self

        X = self._build_features(prices)
        if len(X) < 50:
            logger.warning("Insufficient data to fit HMM (need >=50 bars)")
            return self

        self._model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=42,
        )
        self._model.fit(X)
        self._fitted = True
        self._label_states()
        return self

    def _label_states(self) -> None:
        """Map HMM state indices to human-readable labels based on learned means."""
        if not self._fitted or self._model is None:
            return

        means = self._model.means_  # shape (n_states, n_features)
        # Feature order: [log_ret, vol, autocorr]
        vol_idx = 1
        ac_idx = 2

        vols = means[:, vol_idx]
        acs = means[:, ac_idx]

        high_vol_state = int(np.argmax(vols))
        trending_candidates = [i for i in range(self.n_states) if i != high_vol_state]
        trending_state = max(trending_candidates, key=lambda i: acs[i])
        mean_rev_state = min(trending_candidates, key=lambda i: acs[i])

        self._state_map = {
            high_vol_state: "VOLATILE",
            trending_state: "TRENDING",
            mean_rev_state: "MEAN_REVERTING",
        }
        logger.info(f"HMM state map: {self._state_map}")

    def predict(self, prices: pd.Series) -> pd.Series:
        """Predict regime for each bar.

        Args:
            prices: Price series (must include enough history to build features).

        Returns:
            pd.Series of regime labels aligned with the price index.
            Bars without enough history are labeled 'UNKNOWN'.
        """
        if not self._fitted or self._model is None:
            return pd.Series("UNKNOWN", index=prices.index)

        X = self._build_features(prices)
        feature_index = prices.index[-len(X):]  # align to price index

        raw_states = self._model.predict(X)
        labels = [self._state_map.get(s, "UNKNOWN") for s in raw_states]

        result = pd.Series("UNKNOWN", index=prices.index, dtype=str)
        result.loc[feature_index] = labels
        return result

    def predict_current(self, prices: pd.Series) -> str:
        """Return the current (most recent) regime label."""
        predicted = self.predict(prices)
        return str(predicted.dropna().iloc[-1]) if not predicted.empty else "UNKNOWN"

    def transition_matrix(self) -> pd.DataFrame | None:
        """Return the HMM transition probability matrix as a DataFrame."""
        if not self._fitted or self._model is None:
            return None

        mat = self._model.transmat_
        labels = [self._state_map.get(i, f"State{i}") for i in range(self.n_states)]
        return pd.DataFrame(mat, index=labels, columns=labels)

    def regime_persistence(self) -> dict[str, float]:
        """Return average number of consecutive bars in each regime (self-transition prob)."""
        if not self._fitted or self._model is None:
            return {}

        result = {}
        for i in range(self.n_states):
            self_prob = float(self._model.transmat_[i, i])
            # E[duration] = 1 / (1 - self_prob) for geometric distribution
            avg_duration = 1.0 / (1.0 - self_prob) if self_prob < 1.0 else float("inf")
            label = self._state_map.get(i, f"State{i}")
            result[label] = round(avg_duration, 1)
        return result

    def format_report(self, prices: pd.Series | None = None) -> str:
        """Return a markdown summary of the HMM model."""
        lines = ["## HMM Regime Detection (3-State GaussianHMM)", ""]

        if not self._fitted:
            lines.append("*Model not fitted.*")
            return "\n".join(lines)

        tm = self.transition_matrix()
        if tm is not None:
            lines.append("### Transition Matrix")
            try:
                lines.append(tm.round(3).to_markdown())
            except Exception:
                lines.append(str(tm.round(3)))
            lines.append("")

        persistence = self.regime_persistence()
        lines.append("### Regime Persistence (avg bars)")
        for regime, dur in persistence.items():
            lines.append(f"- **{regime}**: {dur:.1f} bars")
        lines.append("")

        if prices is not None:
            predicted = self.predict(prices)
            counts = predicted.value_counts()
            total = len(predicted)
            lines.append("### Regime Distribution")
            for regime in STATE_LABELS + ["UNKNOWN"]:
                cnt = counts.get(regime, 0)
                lines.append(f"- **{regime}**: {cnt} bars ({cnt/total*100:.1f}%)")

        return "\n".join(lines)
