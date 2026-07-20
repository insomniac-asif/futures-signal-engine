"""Delta flip indicator — detects cumulative delta direction reversals.

Depends on ``cumulative_delta`` column produced by orderflow.py.

Adds columns:
- delta_trend: 'POSITIVE' / 'NEGATIVE' / 'NEUTRAL'  (5-bar EMA direction)
- delta_flip: True on the bar where delta_trend changes direction
- delta_flip_direction: 'BULL_FLIP' (neg→pos), 'BEAR_FLIP' (pos→neg), or ''
- bars_since_flip: how many bars have elapsed since the last flip (int)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_delta_flip(
    df: pd.DataFrame,
    lookback: int = 20,
) -> pd.DataFrame:
    """Detect cumulative delta direction reversals.

    Args:
        df: DataFrame that already contains a ``cumulative_delta`` column
            (produced by :func:`src.indicators.orderflow.add_orderflow_context`).
            If the column is absent the four new columns are added with neutral
            defaults so downstream code never KeyErrors.
        lookback: EMA span for smoothing cumulative delta (default 20).

    Returns:
        DataFrame with four new columns appended (vectorised, no row loops).
    """
    df = df.copy()

    if "cumulative_delta" not in df.columns:
        df["delta_trend"] = "NEUTRAL"
        df["delta_flip"] = False
        df["delta_flip_direction"] = ""
        df["bars_since_flip"] = 0
        return df

    # Smooth with a short EMA to remove noise (5-bar span, not `lookback`)
    delta_ema = df["cumulative_delta"].ewm(span=5, adjust=False).mean()

    # Classify trend direction
    trend = pd.Series("NEUTRAL", index=df.index, dtype=object)
    trend[delta_ema > 0] = "POSITIVE"
    trend[delta_ema < 0] = "NEGATIVE"

    # Detect flips: where trend changes AND is not NEUTRAL on either side
    prev_trend = trend.shift(1)
    flip = (trend != prev_trend) & (trend != "NEUTRAL") & (prev_trend != "NEUTRAL")

    # Flip direction label
    flip_dir = pd.Series("", index=df.index, dtype=object)
    bull_mask = flip & (trend == "POSITIVE")
    bear_mask = flip & (trend == "NEGATIVE")
    flip_dir[bull_mask] = "BULL_FLIP"
    flip_dir[bear_mask] = "BEAR_FLIP"

    # Bars since last flip (vectorised cumcount trick)
    # Build a group counter: increments every time a flip occurs
    flip_group = flip.cumsum()
    bars_since = df.groupby(flip_group).cumcount()

    df["delta_trend"] = trend
    df["delta_flip"] = flip
    df["delta_flip_direction"] = flip_dir
    df["bars_since_flip"] = bars_since.astype(int)

    return df
