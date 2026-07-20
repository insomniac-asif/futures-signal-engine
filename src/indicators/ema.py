"""Exponential Moving Average calculations."""

from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average.

    Args:
        series: Price series (typically close prices).
        period: EMA lookback period.

    Returns:
        EMA series with same index as input.
    """
    return series.ewm(span=period, adjust=False).mean()


def add_emas(
    df: pd.DataFrame,
    periods: list[int] | None = None,
    source_col: str = "close",
) -> pd.DataFrame:
    """Add EMA columns to a DataFrame.

    Args:
        df: OHLCV DataFrame.
        periods: List of EMA periods to calculate. Defaults to [9, 21, 50].
        source_col: Column to calculate EMAs from.

    Returns:
        DataFrame with added ema_{period} columns.
    """
    if periods is None:
        periods = [9, 21, 50]

    df = df.copy()
    for period in periods:
        df[f"ema_{period}"] = ema(df[source_col], period)

    return df
