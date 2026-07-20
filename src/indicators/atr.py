"""Average True Range (ATR) for volatility measurement, stop placement, and position sizing."""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    """Calculate True Range for each bar.

    TR = max(high - low, |high - prev_close|, |low - prev_close|)

    Args:
        df: OHLCV DataFrame.

    Returns:
        Series of True Range values.
    """
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average True Range using Wilder's smoothing.

    Args:
        df: OHLCV DataFrame.
        period: ATR lookback period. Default 14.

    Returns:
        ATR series.
    """
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def add_atr(
    df: pd.DataFrame,
    period: int = 14,
) -> pd.DataFrame:
    """Add ATR column to a DataFrame.

    Args:
        df: OHLCV DataFrame.
        period: ATR lookback period.

    Returns:
        DataFrame with added 'atr' column.
    """
    df = df.copy()
    df["atr"] = atr(df, period)
    return df
