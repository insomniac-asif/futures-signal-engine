"""Markov chain regime model — predicts what market state comes NEXT.

Unlike a snapshot regime detector that says "trending now," the Markov chain
uses transition probabilities to say "we're ranging, and there's a 35% chance
the next state is breakout."

This directly tells TheBrain which strategy to prefer.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MarkovRegimeModel:
    """Markov chain for market regime transitions."""

    STATES = [
        "TRENDING_UP", "TRENDING_DOWN", "RANGING",
        "CHOPPY", "BREAKOUT_UP", "BREAKOUT_DOWN", "REVERSAL"
    ]

    def __init__(self):
        n = len(self.STATES)
        # Start with uniform transitions
        self.transition_matrix: np.ndarray = np.ones((n, n)) / n
        self.current_state: dict[str, str] = {}
        self.state_duration: dict[str, int] = {}
        self._fitted: dict[str, bool] = {}

    def fit(self, df: pd.DataFrame, instrument: str) -> dict:
        """Build transition matrix from historical 5m OHLCV data.

        Args:
            df: DataFrame with open, high, low, close, volume columns.
                Should have indicator columns (ema_9, ema_21, atr, rsi, adx) if available.
            instrument: ES, NQ, or GC

        Returns:
            Dict with fit statistics.
        """
        if df is None or len(df) < 100:
            return {"error": "insufficient_data", "bars": len(df) if df is not None else 0}

        # Classify each bar's state
        states = self._classify_sequence(df)

        if len(states) < 50:
            return {"error": "too_few_classified_states", "classified": len(states)}

        # Build transition count matrix
        n = len(self.STATES)
        counts = np.zeros((n, n))
        state_indices = {s: i for i, s in enumerate(self.STATES)}

        for i in range(len(states) - 1):
            from_idx = state_indices.get(states[i])
            to_idx = state_indices.get(states[i + 1])
            if from_idx is not None and to_idx is not None:
                counts[from_idx][to_idx] += 1

        # Normalize to probabilities (add small smoothing to avoid zeros)
        counts += 0.1  # Laplace smoothing
        row_sums = counts.sum(axis=1, keepdims=True)
        self.transition_matrix = counts / row_sums

        # Set current state from last bar
        self.current_state[instrument] = states[-1]
        self.state_duration[instrument] = self._count_trailing_same(states)
        self._fitted[instrument] = True

        # Compute state distribution
        state_counts = {}
        for s in states:
            state_counts[s] = state_counts.get(s, 0) + 1

        return {
            "instrument": instrument,
            "bars_analyzed": len(df),
            "states_classified": len(states),
            "current_state": states[-1],
            "state_duration": self.state_duration[instrument],
            "state_distribution": {s: round(c / len(states) * 100, 1) for s, c in state_counts.items()},
        }

    def _classify_sequence(self, df: pd.DataFrame) -> list[str]:
        """Classify regime state for each bar using a rolling window."""
        states = []
        close = df["close"].values.astype(float)
        open_ = df["open"].values.astype(float)
        high = df["high"].values.astype(float)
        low = df["low"].values.astype(float)
        volume = df["volume"].values.astype(float) if "volume" in df.columns else np.ones(len(df))

        # Compute indicators if not present
        ema_9 = self._ema(close, 9)
        ema_21 = self._ema(close, 21)

        for i in range(21, len(df)):
            window = 12  # look back 12 bars for classification
            start = max(0, i - window)

            # ADX approximation
            adx = self._approx_adx(high[start:i+1], low[start:i+1], close[start:i+1])

            # EMA relationship
            ema_bull = ema_9[i] > ema_21[i]

            # Price making higher highs / lower lows
            recent_highs = high[max(0,i-5):i+1]
            recent_lows = low[max(0,i-5):i+1]
            higher_highs = all(recent_highs[j] >= recent_highs[j-1] for j in range(1, len(recent_highs))) if len(recent_highs) > 2 else False
            lower_lows = all(recent_lows[j] <= recent_lows[j-1] for j in range(1, len(recent_lows))) if len(recent_lows) > 2 else False

            # Volume spike
            avg_vol = float(np.mean(volume[max(0,i-20):i])) if i > 20 else float(np.mean(volume[:i+1]))
            vol_spike = volume[i] > avg_vol * 1.5 if avg_vol > 0 else False

            # Bar range vs average
            bar_range = high[i] - low[i]
            avg_range = float(np.mean(high[max(0,i-14):i+1] - low[max(0,i-14):i+1]))
            big_bar = bar_range > avg_range * 1.5 if avg_range > 0 else False

            # RSI approximation
            rsi = self._approx_rsi(close[max(0,i-14):i+1])

            # Wick ratio (choppiness indicator)
            body = abs(close[i] - open_[i])
            total_range = high[i] - low[i]
            wick_ratio = 1 - (body / total_range) if total_range > 0 else 0.5

            # Classify
            if big_bar and vol_spike and close[i] > open_[i]:
                state = "BREAKOUT_UP"
            elif big_bar and vol_spike and close[i] < open_[i]:
                state = "BREAKOUT_DOWN"
            elif rsi > 70 and close[i] < open_[i] and not ema_bull:
                state = "REVERSAL"
            elif rsi < 30 and close[i] > open_[i] and ema_bull:
                state = "REVERSAL"
            elif adx > 25 and ema_bull and higher_highs:
                state = "TRENDING_UP"
            elif adx > 25 and not ema_bull and lower_lows:
                state = "TRENDING_DOWN"
            elif adx < 15 and wick_ratio > 0.6:
                state = "CHOPPY"
            elif adx < 20:
                state = "RANGING"
            elif ema_bull:
                state = "TRENDING_UP"
            else:
                state = "TRENDING_DOWN"

            states.append(state)

        return states

    def _count_trailing_same(self, states: list[str]) -> int:
        """Count how many bars the current state has persisted."""
        if not states:
            return 0
        current = states[-1]
        count = 0
        for s in reversed(states):
            if s == current:
                count += 1
            else:
                break
        return count

    def predict_next_state(self, instrument: str) -> dict[str, float]:
        """Probability distribution over next state."""
        if instrument not in self._fitted:
            return {s: 1.0 / len(self.STATES) for s in self.STATES}

        current = self.current_state.get(instrument, "RANGING")
        idx = self.STATES.index(current) if current in self.STATES else 2  # default RANGING
        probs = self.transition_matrix[idx]
        return dict(zip(self.STATES, [float(p) for p in probs]))

    def get_strategy_bias(self, instrument: str) -> dict[str, Any]:
        """Translate state probabilities into strategy preferences."""
        probs = self.predict_next_state(instrument)
        current = self.current_state.get(instrument, "UNKNOWN")
        duration = self.state_duration.get(instrument, 0)

        breakout_prob = probs.get("BREAKOUT_UP", 0) + probs.get("BREAKOUT_DOWN", 0)
        ranging_prob = probs.get("RANGING", 0)
        trend_prob = probs.get("TRENDING_UP", 0) + probs.get("TRENDING_DOWN", 0)
        chop_prob = probs.get("CHOPPY", 0)
        reversal_prob = probs.get("REVERSAL", 0)

        # Strategy WR adjustments (capped at +/-5)
        level_break_boost = int(min(5, max(-5, (breakout_prob - 0.15) * 30)))
        level_rejection_boost = int(min(5, max(-5, (ranging_prob - 0.15) * 30)))
        chop_penalty = int(min(0, max(-10, chop_prob * -15)))

        # Direction bias
        up_prob = probs.get("TRENDING_UP", 0) + probs.get("BREAKOUT_UP", 0)
        down_prob = probs.get("TRENDING_DOWN", 0) + probs.get("BREAKOUT_DOWN", 0)
        trend_direction = "UP" if up_prob > down_prob else "DOWN" if down_prob > up_prob else "NEUTRAL"

        # Top predicted state
        top_state = max(probs, key=probs.get)
        top_prob = probs[top_state]

        explanation = (
            f"Currently {current.replace('_', ' ')} for {duration} bars. "
            f"Most likely next: {top_state.replace('_', ' ')} ({top_prob:.0%}). "
        )
        if breakout_prob > 0.3:
            explanation += "Favor breakout trades. "
        if ranging_prob > 0.35:
            explanation += "Favor rejection trades. "
        if chop_prob > 0.25:
            explanation += "Reduce size — chop likely. "

        return {
            "level_break_boost": level_break_boost,
            "level_rejection_boost": level_rejection_boost,
            "chop_penalty": chop_penalty,
            "trend_direction": trend_direction,
            "confidence": round(top_prob, 3),
            "state_duration": duration,
            "current_state": current,
            "next_state_probs": {k: round(v, 3) for k, v in probs.items()},
            "explanation": explanation.strip(),
        }

    def update_state(self, instrument: str, df: pd.DataFrame) -> str:
        """Update current state from latest data without refitting the matrix."""
        if df is None or len(df) < 25:
            return self.current_state.get(instrument, "UNKNOWN")

        states = self._classify_sequence(df)
        if states:
            new_state = states[-1]
            old_state = self.current_state.get(instrument)
            if new_state == old_state:
                self.state_duration[instrument] = self.state_duration.get(instrument, 0) + 1
            else:
                self.state_duration[instrument] = 1
            self.current_state[instrument] = new_state
            return new_state
        return self.current_state.get(instrument, "UNKNOWN")

    # -- Helper calculations ---------------------------------------------------

    @staticmethod
    def _ema(values: np.ndarray, period: int) -> np.ndarray:
        alpha = 2.0 / (period + 1)
        ema = np.zeros_like(values, dtype=float)
        ema[0] = values[0]
        for i in range(1, len(values)):
            ema[i] = alpha * values[i] + (1 - alpha) * ema[i - 1]
        return ema

    @staticmethod
    def _approx_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
        if len(high) < period + 1:
            return 20.0
        tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
        atr = np.mean(tr[-period:])
        if atr <= 0:
            return 20.0
        up = high[1:] - high[:-1]
        down = low[:-1] - low[1:]
        plus_dm = np.where((up > down) & (up > 0), up, 0)
        minus_dm = np.where((down > up) & (down > 0), down, 0)
        plus_di = np.mean(plus_dm[-period:]) / atr * 100
        minus_di = np.mean(minus_dm[-period:]) / atr * 100
        di_sum = plus_di + minus_di
        return abs(plus_di - minus_di) / di_sum * 100 if di_sum > 0 else 0

    @staticmethod
    def _approx_rsi(close: np.ndarray, period: int = 14) -> float:
        if len(close) < period + 1:
            return 50.0
        deltas = np.diff(close[-(period+1):])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        if avg_loss == 0:
            return 100.0
        return 100 - 100 / (1 + avg_gain / avg_loss)

    def get_transition_matrix_display(self) -> str:
        """Pretty-print the transition matrix."""
        header = "FROM \\ TO   " + "  ".join(f"{s[:8]:>8}" for s in self.STATES)
        rows = [header]
        for i, from_state in enumerate(self.STATES):
            row_vals = "  ".join(f"{self.transition_matrix[i][j]:8.1%}" for j in range(len(self.STATES)))
            rows.append(f"{from_state[:11]:<11} {row_vals}")
        return "\n".join(rows)
