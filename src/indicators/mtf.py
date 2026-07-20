"""Multi-Timeframe Analysis — resamples 5-min data and assesses confluence.

Resamples to 15-min and 1-hour, runs market structure and FVG detection
on each, and returns a confluence assessment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.feeds import resample
from src.indicators.market_structure import add_market_structure
from src.indicators.fvg import add_fvg


def add_mtf_context(
    df: pd.DataFrame,
    swing_lookback_15m: int = 5,
    swing_lookback_1h: int = 5,
) -> pd.DataFrame:
    """Add multi-timeframe context columns to a 5-min DataFrame.

    Resamples to 15-min and 1-hour, runs market structure on each,
    and produces a confluence score. Uses merge_asof for O(n) mapping.

    Args:
        df: 5-min OHLCV DataFrame with tz-aware DatetimeIndex.
        swing_lookback_15m: Swing lookback for 15-min structure.
        swing_lookback_1h: Swing lookback for 1-hour structure.

    Returns:
        DataFrame with added columns: mtf_15m_structure, mtf_1h_structure,
        mtf_confluence.
    """
    df = df.copy()
    n = len(df)

    # Default values
    df["mtf_15m_structure"] = "NEUTRAL"
    df["mtf_1h_structure"] = "NEUTRAL"
    df["mtf_confluence"] = "WEAK"

    if n < 20:
        return df

    # Resample to 15-min
    try:
        df_15m = resample(df[["open", "high", "low", "close", "volume"]], "15min")
        if len(df_15m) >= 15:
            df_15m = add_market_structure(df_15m, swing_lookback=swing_lookback_15m)
        else:
            df_15m["structure_direction"] = "NEUTRAL"
    except Exception:
        df_15m = pd.DataFrame()

    # Resample to 1-hour
    try:
        df_1h = resample(df[["open", "high", "low", "close", "volume"]], "1h")
        if len(df_1h) >= 15:
            df_1h = add_market_structure(df_1h, swing_lookback=swing_lookback_1h)
        else:
            df_1h["structure_direction"] = "NEUTRAL"
    except Exception:
        df_1h = pd.DataFrame()

    # Map higher TF structure back to 5-min bars using merge_asof (O(n))
    if len(df_15m) > 0 and "structure_direction" in df_15m.columns:
        htf_15m = df_15m[["structure_direction"]].rename(
            columns={"structure_direction": "mtf_15m_structure"}
        )
        merged = pd.merge_asof(
            df[[]],  # Just the index
            htf_15m,
            left_index=True,
            right_index=True,
            direction="backward",
        )
        df["mtf_15m_structure"] = merged["mtf_15m_structure"].fillna("NEUTRAL")

    if len(df_1h) > 0 and "structure_direction" in df_1h.columns:
        htf_1h = df_1h[["structure_direction"]].rename(
            columns={"structure_direction": "mtf_1h_structure"}
        )
        merged = pd.merge_asof(
            df[[]],
            htf_1h,
            left_index=True,
            right_index=True,
            direction="backward",
        )
        df["mtf_1h_structure"] = merged["mtf_1h_structure"].fillna("NEUTRAL")

    # Assess confluence — vectorized via apply
    s5_col = df["structure_direction"] if "structure_direction" in df.columns else pd.Series("NEUTRAL", index=df.index)
    df["mtf_confluence"] = [
        _assess_confluence(s5, s15, s1h)
        for s5, s15, s1h in zip(s5_col, df["mtf_15m_structure"], df["mtf_1h_structure"])
    ]

    return df


def _assess_confluence(s5: str, s15: str, s1h: str) -> str:
    """Assess multi-timeframe confluence.

    Args:
        s5: 5-min structure direction.
        s15: 15-min structure direction.
        s1h: 1-hour structure direction.

    Returns:
        "STRONG", "MODERATE", "WEAK", or "CONFLICTING".
    """
    directions = [s5, s15, s1h]
    non_neutral = [d for d in directions if d != "NEUTRAL"]

    if not non_neutral:
        return "WEAK"

    # All agree
    if len(set(non_neutral)) == 1:
        if len(non_neutral) == 3:
            return "STRONG"
        elif len(non_neutral) == 2:
            return "MODERATE"
        else:
            return "WEAK"

    # Mixed directions = conflicting
    if "BULLISH" in non_neutral and "BEARISH" in non_neutral:
        return "CONFLICTING"

    return "MODERATE"
