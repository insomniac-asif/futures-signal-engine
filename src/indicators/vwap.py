"""VWAP (Volume-Weighted Average Price) with standard deviation bands."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_vwap(
    df: pd.DataFrame,
    bands: list[float] | None = None,
) -> pd.DataFrame:
    """Add VWAP and optional standard deviation bands to a DataFrame.

    VWAP resets at the start of each trading day. Uses the typical price
    (high + low + close) / 3 weighted by volume.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        bands: List of standard deviation multipliers for bands.
            Defaults to [1.0, 2.0] which adds ±1σ and ±2σ bands.

    Returns:
        DataFrame with added columns: vwap, and optionally
        vwap_upper_1, vwap_lower_1, vwap_upper_2, vwap_lower_2, etc.
    """
    if bands is None:
        bands = [1.0, 2.0]

    df = df.copy()
    typical_price = (df["high"] + df["low"] + df["close"]) / 3

    # Group by date for daily VWAP reset
    groups = df.groupby(df.index.date)

    vwap_values = pd.Series(np.nan, index=df.index, dtype=float)
    vwap_std_values = pd.Series(np.nan, index=df.index, dtype=float)

    for _, group in groups:
        tp = typical_price.loc[group.index]
        vol = df.loc[group.index, "volume"]

        cum_tp_vol = (tp * vol).cumsum()
        cum_vol = vol.cumsum()

        day_vwap = cum_tp_vol / cum_vol

        # Standard deviation of typical price from VWAP, volume-weighted
        cum_tp2_vol = (tp**2 * vol).cumsum()
        variance = (cum_tp2_vol / cum_vol) - day_vwap**2
        variance = variance.clip(lower=0)
        day_std = np.sqrt(variance)

        vwap_values.loc[group.index] = day_vwap
        vwap_std_values.loc[group.index] = day_std

    df["vwap"] = vwap_values

    for mult in bands:
        suffix = str(mult).replace(".", "_")
        df[f"vwap_upper_{suffix}"] = vwap_values + mult * vwap_std_values
        df[f"vwap_lower_{suffix}"] = vwap_values - mult * vwap_std_values

    return df


def vwap_distance(df: pd.DataFrame, atr_col: str = "atr") -> pd.Series:
    """Calculate distance from close to VWAP in ATR units.

    Requires vwap and atr columns to already exist on the DataFrame.

    Args:
        df: DataFrame with 'close', 'vwap', and ATR columns.
        atr_col: Name of the ATR column.

    Returns:
        Series of signed distance (positive = above VWAP, negative = below).
    """
    return (df["close"] - df["vwap"]) / df[atr_col]
