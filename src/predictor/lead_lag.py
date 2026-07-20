"""Lead-lag detection — finds which instrument moves first.

If NQ drops 0.5% and ES hasn't moved yet, ES is likely to follow.
Detects this by computing cross-correlations at different lags.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class LeadLagDetector:
    """Detects lead-lag relationships between ES, NQ, and GC."""

    def __init__(self):
        self._last_result: dict[str, dict] = {}
        self._leader_moved: dict[str, bool] = {}

    def detect(self, returns: dict[str, np.ndarray]) -> dict[str, Any]:
        """Detect lead-lag from recent returns.

        Args:
            returns: dict of instrument -> array of returns (last 50 bars)

        Returns:
            Dict with leader, follower, lag, correlation, and tradeable flag.
        """
        result = {
            "leader": None,
            "follower": None,
            "lag_bars": 0,
            "correlation": 0.0,
            "tradeable": False,
            "pairs": {},
            "explanation": "No clear lead-lag relationship detected.",
        }

        pairs = [("ES", "NQ"), ("ES", "GC"), ("NQ", "GC")]
        best_corr = 0.0
        best_pair = None
        best_lag = 0

        for inst_a, inst_b in pairs:
            ret_a = returns.get(inst_a)
            ret_b = returns.get(inst_b)

            if ret_a is None or ret_b is None or len(ret_a) < 20 or len(ret_b) < 20:
                continue

            # Truncate to same length
            n = min(len(ret_a), len(ret_b))
            ret_a = ret_a[-n:]
            ret_b = ret_b[-n:]

            # Test lags -3 to +3
            pair_result = {"lag_correlations": {}}
            for lag in range(-3, 4):
                if lag == 0:
                    corr = float(np.corrcoef(ret_a, ret_b)[0, 1])
                elif lag > 0:
                    # A leads B by `lag` bars
                    corr = float(np.corrcoef(ret_a[:-lag], ret_b[lag:])[0, 1])
                else:
                    # B leads A by `abs(lag)` bars
                    al = abs(lag)
                    corr = float(np.corrcoef(ret_a[al:], ret_b[:-al])[0, 1])

                if np.isnan(corr):
                    corr = 0.0
                pair_result["lag_correlations"][lag] = round(corr, 3)

                # Track best non-zero lag (zero lag = simultaneous = no edge)
                if lag != 0 and abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_pair = (inst_a, inst_b)
                    best_lag = lag

            result["pairs"][f"{inst_a}_{inst_b}"] = pair_result

        if best_pair and abs(best_corr) > 0.3:
            if best_lag > 0:
                leader = best_pair[0]
                follower = best_pair[1]
            else:
                leader = best_pair[1]
                follower = best_pair[0]

            result["leader"] = leader
            result["follower"] = follower
            result["lag_bars"] = abs(best_lag)
            result["correlation"] = round(abs(best_corr), 3)
            result["tradeable"] = abs(best_corr) > 0.4 and abs(best_lag) >= 1
            result["explanation"] = (
                f"{leader} is leading {follower} by {abs(best_lag)} bar(s) "
                f"(correlation: {abs(best_corr):.0%}). "
                f"When {leader} moves, expect {follower} to follow."
            )

            self._last_result = result

        return result

    def detect_from_dataframes(self, data: dict[str, Any]) -> dict[str, Any]:
        """Detect from prepared DataFrames (convenience wrapper)."""
        returns = {}
        for inst, df in data.items():
            if df is not None and len(df) >= 50 and "close" in df.columns:
                close = df["close"].values.astype(float)
                ret = np.diff(close[-51:]) / close[-51:-1]
                returns[inst] = ret

        if len(returns) < 2:
            return {"leader": None, "follower": None, "tradeable": False,
                    "explanation": "Insufficient data for lead-lag analysis."}

        return self.detect(returns)

    def leader_just_moved(self, instrument: str, data, threshold_pct: float = 0.1) -> bool:
        """Check if the leader instrument just made a significant move.

        If so, the follower instrument should see a boosted signal confidence.
        """
        result = self._last_result
        if not result or result.get("leader") != instrument:
            return False

        if data is not None and len(data) >= 2:
            last_return = abs(float(data["close"].iloc[-1] - data["close"].iloc[-2])) / float(data["close"].iloc[-2]) * 100
            return last_return > threshold_pct
        return False

    def get_follower_boost(self, instrument: str) -> int:
        """WR boost for a follower instrument when the leader just moved.

        Returns 0-5% boost.
        """
        result = self._last_result
        if not result or not result.get("tradeable"):
            return 0
        if result.get("follower") == instrument:
            corr = result.get("correlation", 0)
            if corr > 0.6:
                return 5
            elif corr > 0.4:
                return 3
        return 0
