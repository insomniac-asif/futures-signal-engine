"""Kalman Filter Fair Value — smoothed price estimate with uncertainty bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_kalman(
    df: pd.DataFrame,
    process_noise: float = 0.01,
    measurement_noise: float = 0.1,
    source_col: str = "close",
) -> pd.DataFrame:
    """Add Kalman Filter fair value estimate to DataFrame.

    Runs a 1-D Kalman filter (random-walk state model) on close prices to
    estimate the latent "true" fair value and its uncertainty at each bar.

    Predict step:
        x_pred = x_prev            (state is a random walk)
        p_pred = p_prev + Q        (uncertainty grows each step)

    Update step:
        K = p_pred / (p_pred + R)  (Kalman gain)
        x = x_pred + K * (z - x_pred)
        p = (1 - K) * p_pred

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        process_noise: State transition noise Q. Higher = more responsive filter.
        measurement_noise: Observation noise R. Higher = smoother estimate.
        source_col: Column to filter. Default "close".

    Returns:
        DataFrame with added columns:
            - kalman_price: estimated fair value
            - kalman_upper: fair value + 2 * sqrt(state_variance)
            - kalman_lower: fair value - 2 * sqrt(state_variance)
            - kalman_deviation: z-score = (close - kalman_price) / sqrt(state_variance)
            - kalman_signal: "OVERBOUGHT" / "OVERSOLD" / "FAIR"
    """
    df = df.copy()

    prices = df[source_col].values
    n = len(prices)

    kalman_price = np.empty(n, dtype=float)
    state_variance = np.empty(n, dtype=float)

    # Initialise: first estimate is the first observed price
    x = prices[0]
    p = 1.0  # Initial state variance

    Q = process_noise
    R = measurement_noise

    for i in range(n):
        # Predict
        x_pred = x
        p_pred = p + Q

        # Update
        K = p_pred / (p_pred + R)
        x = x_pred + K * (prices[i] - x_pred)
        p = (1.0 - K) * p_pred

        kalman_price[i] = x
        state_variance[i] = p

    sigma = np.sqrt(state_variance)
    df["kalman_price"] = kalman_price
    df["kalman_upper"] = kalman_price + 2.0 * sigma
    df["kalman_lower"] = kalman_price - 2.0 * sigma

    # z-score: how many sigmas is current price from fair value?
    # Guard against near-zero sigma on initialisation
    safe_sigma = np.where(sigma > 1e-10, sigma, 1e-10)
    df["kalman_deviation"] = (df[source_col].values - kalman_price) / safe_sigma

    df["kalman_signal"] = np.where(
        df["kalman_deviation"] > 2.0, "OVERBOUGHT",
        np.where(df["kalman_deviation"] < -2.0, "OVERSOLD", "FAIR"),
    )

    return df
