"""Relative Strength Index (RSI) for momentum and divergence detection."""

from __future__ import annotations

import pandas as pd


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI using Wilder's smoothing method.

    Args:
        series: Price series (typically close prices).
        period: RSI lookback period. Default 14.

    Returns:
        RSI series (0-100 scale).
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_rsi(
    df: pd.DataFrame,
    period: int = 14,
    source_col: str = "close",
) -> pd.DataFrame:
    """Add RSI column to a DataFrame.

    Args:
        df: OHLCV DataFrame.
        period: RSI lookback period.
        source_col: Column to calculate RSI from.

    Returns:
        DataFrame with added 'rsi' column.
    """
    df = df.copy()
    df["rsi"] = rsi(df[source_col], period)
    return df
