"""Stochastic Oscillator — overbought/oversold detection with crossover signals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_stochastic(
    df: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 3,
) -> pd.DataFrame:
    """Add Stochastic Oscillator columns to DataFrame.

    Computes the slow stochastic (%K smoothed, %D = SMA of smoothed %K) and
    classifies the oscillator zone and crossover events.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        k_period: Lookback period for raw %K. Default 14.
        d_period: SMA period for %D signal line. Default 3.
        smooth_k: SMA period to smooth raw %K into slow %K. Default 3.

    Returns:
        DataFrame with added columns:
            - stoch_k: slow %K (smoothed raw %K)
            - stoch_d: %D = SMA(stoch_k, d_period)
            - stoch_zone: "OVERSOLD" / "OVERBOUGHT" / "NEUTRAL"
            - stoch_cross: "BULL_CROSS" / "BEAR_CROSS" / ""
    """
    df = df.copy()

    lowest_low = df["low"].rolling(window=k_period, min_periods=1).min()
    highest_high = df["high"].rolling(window=k_period, min_periods=1).max()

    hl_range = highest_high - lowest_low
    # Avoid division by zero when high == low
    raw_k = np.where(
        hl_range > 0,
        (df["close"] - lowest_low) / hl_range * 100.0,
        50.0,
    )
    raw_k_series = pd.Series(raw_k, index=df.index)

    # Slow %K is the SMA of raw %K
    df["stoch_k"] = raw_k_series.rolling(window=smooth_k, min_periods=1).mean()
    df["stoch_d"] = df["stoch_k"].rolling(window=d_period, min_periods=1).mean()

    df["stoch_zone"] = np.where(
        df["stoch_k"] < 20, "OVERSOLD",
        np.where(df["stoch_k"] > 80, "OVERBOUGHT", "NEUTRAL"),
    )

    # Crossover events: %K crosses %D only within the OB/OS zones
    prev_k = df["stoch_k"].shift(1)
    prev_d = df["stoch_d"].shift(1)
    prev_k_below = prev_k < prev_d
    curr_k_above = df["stoch_k"] >= df["stoch_d"]
    bull_cross = prev_k_below & curr_k_above & (df["stoch_k"] < 20)

    prev_k_above = prev_k > prev_d
    curr_k_below = df["stoch_k"] <= df["stoch_d"]
    bear_cross = prev_k_above & curr_k_below & (df["stoch_k"] > 80)

    df["stoch_cross"] = np.where(
        bull_cross, "BULL_CROSS",
        np.where(bear_cross, "BEAR_CROSS", ""),
    )

    return df
