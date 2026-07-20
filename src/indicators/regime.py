"""Market regime classifier — trending, ranging, or choppy.

Uses ADX for trend strength and ATR ratio for volatility context.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.models import Regime


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate Average Directional Index (ADX).

    Args:
        df: OHLCV DataFrame.
        period: ADX lookback period.

    Returns:
        ADX series (0-100 scale).
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    # Directional movement
    plus_dm = (high - prev_high).clip(lower=0)
    minus_dm = (prev_low - low).clip(lower=0)

    # Zero out the lesser DM
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0)

    # True Range
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Wilder's smoothing
    alpha = 1.0 / period
    atr_smooth = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_smooth)
    minus_di = 100 * (minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_smooth)

    # DX and ADX
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    dx = dx.replace([np.inf, -np.inf], np.nan)
    return dx.ewm(alpha=alpha, adjust=False).mean()


def classify_regime(
    df: pd.DataFrame,
    adx_period: int = 14,
    atr_period: int = 14,
    trending_threshold: float = 25.0,
    choppy_threshold: float = 15.0,
) -> pd.Series:
    """Classify market regime for each bar.

    Classification logic:
    - ADX > trending_threshold → TRENDING
    - ADX < choppy_threshold → CHOPPY
    - Otherwise → RANGING

    Args:
        df: OHLCV DataFrame.
        adx_period: ADX calculation period.
        atr_period: ATR calculation period (reserved for future volatility context).
        trending_threshold: ADX above this = trending.
        choppy_threshold: ADX below this = choppy.

    Returns:
        Series of Regime enum values.
    """
    adx_values = adx(df, adx_period)

    conditions = [
        adx_values >= trending_threshold,
        adx_values <= choppy_threshold,
    ]
    choices = [Regime.TRENDING.value, Regime.CHOPPY.value]

    return pd.Series(
        np.select(conditions, choices, default=Regime.RANGING.value),
        index=df.index,
    )


def add_regime(
    df: pd.DataFrame,
    adx_period: int = 14,
    trending_threshold: float = 25.0,
    choppy_threshold: float = 15.0,
) -> pd.DataFrame:
    """Add regime classification and ADX columns to a DataFrame.

    Args:
        df: OHLCV DataFrame.
        adx_period: ADX calculation period.
        trending_threshold: ADX above this = trending.
        choppy_threshold: ADX below this = choppy.

    Returns:
        DataFrame with added 'adx' and 'regime' columns.
    """
    df = df.copy()
    df["adx"] = adx(df, adx_period)
    df["regime"] = classify_regime(df, adx_period, trending_threshold=trending_threshold, choppy_threshold=choppy_threshold)
    return df
