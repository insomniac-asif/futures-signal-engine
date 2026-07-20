"""Standard deviation bands (Bollinger-style) indicator.

Adds columns:
- std_middle: SMA(close, period)
- std_upper: middle + num_std * rolling_std
- std_lower: middle - num_std * rolling_std
- std_width: bandwidth % = (upper - lower) / middle * 100
- std_position: normalised position within bands (0=lower band, 0.5=middle, 1=upper band)
- std_squeeze: True when bandwidth is below its 25th percentile (volatility compression)
"""

from __future__ import annotations

import pandas as pd


def add_std_bands(
    df: pd.DataFrame,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Add Bollinger-style standard deviation bands to a OHLCV DataFrame.

    Args:
        df: DataFrame with at least a ``close`` column.
        period: Lookback window for SMA and rolling std (default 20).
        num_std: Number of standard deviations for upper/lower bands (default 2.0).

    Returns:
        DataFrame with six new columns appended (vectorised, no row loops).
    """
    close = df["close"]

    middle = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=1)

    upper = middle + num_std * std
    lower = middle - num_std * std

    band_range = upper - lower  # avoids division quirks below

    # Bandwidth as % of midline
    std_width = band_range / middle.replace(0, float("nan")) * 100

    # Position within bands: 0 = at lower, 0.5 = at middle, 1 = at upper
    std_position = (close - lower) / band_range.replace(0, float("nan"))

    # Squeeze: bandwidth below its rolling 25th percentile (last 100 bars)
    squeeze_threshold = std_width.rolling(100, min_periods=period).quantile(0.25)
    std_squeeze = std_width < squeeze_threshold

    df = df.copy()
    df["std_middle"] = middle
    df["std_upper"] = upper
    df["std_lower"] = lower
    df["std_width"] = std_width
    df["std_position"] = std_position.clip(0.0, 1.0)
    df["std_squeeze"] = std_squeeze.fillna(False)

    return df
