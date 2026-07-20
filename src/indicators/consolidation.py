"""Consolidation Detector — range compression, squeeze, breakout detection.

Identifies:
- Consolidation periods (range < max_range_atr * ATR over rolling window)
- Volume contraction during consolidation
- Bollinger Band / Keltner Channel squeeze
- Breakout with volume confirmation
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_consolidation(
    df: pd.DataFrame,
    min_bars: int = 8,
    max_range_atr: float = 0.8,
    bb_period: int = 20,
    bb_std: float = 2.0,
    kc_period: int = 20,
    kc_mult: float = 1.5,
    volume_contraction: float = 0.7,
    breakout_volume_mult: float = 1.3,
) -> pd.DataFrame:
    """Add consolidation detection columns to a DataFrame.

    Args:
        df: OHLCV DataFrame with 'atr' column required.
        min_bars: Minimum bars to qualify as consolidation.
        max_range_atr: Max range/ATR ratio for consolidation.
        bb_period: Bollinger Band period.
        bb_std: Bollinger Band standard deviations.
        kc_period: Keltner Channel period.
        kc_mult: Keltner Channel ATR multiplier.
        volume_contraction: Volume must be below this * prior average.
        breakout_volume_mult: Breakout volume must exceed this * consolidation average.

    Returns:
        DataFrame with added columns: is_consolidating, consolidation_high,
        consolidation_low, consolidation_bars, is_squeeze,
        consolidation_breakout, breakout_direction.
    """
    df = df.copy()
    n = len(df)

    if "atr" not in df.columns or n < min_bars:
        df["is_consolidating"] = False
        df["consolidation_high"] = np.nan
        df["consolidation_low"] = np.nan
        df["consolidation_bars"] = 0
        df["is_squeeze"] = False
        df["consolidation_breakout"] = False
        df["breakout_direction"] = ""
        return df

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    volumes = df["volume"].values
    atrs = df["atr"].values

    # Rolling range detection
    is_consol = np.zeros(n, dtype=bool)
    consol_high = np.full(n, np.nan)
    consol_low = np.full(n, np.nan)
    consol_bars = np.zeros(n, dtype=int)

    for i in range(min_bars, n):
        atr_val = atrs[i]
        if np.isnan(atr_val) or atr_val <= 0:
            continue

        window_high = np.max(highs[i - min_bars + 1:i + 1])
        window_low = np.min(lows[i - min_bars + 1:i + 1])
        window_range = window_high - window_low

        if window_range <= max_range_atr * atr_val:
            # Check volume contraction
            window_vol = np.mean(volumes[i - min_bars + 1:i + 1])
            prior_start = max(0, i - min_bars - 50)
            prior_vol = np.mean(volumes[prior_start:i - min_bars + 1]) if i - min_bars > prior_start else window_vol

            if prior_vol > 0 and window_vol <= volume_contraction * prior_vol:
                is_consol[i] = True
                consol_high[i] = window_high
                consol_low[i] = window_low

                # Count consecutive consolidation bars (forward accumulation)
                consol_bars[i] = (consol_bars[i - 1] + 1) if i > 0 and is_consol[i - 1] else 1

    # Squeeze detection: BB inside KC
    bb_mid = pd.Series(closes).rolling(bb_period, min_periods=bb_period).mean().values
    bb_stddev = pd.Series(closes).rolling(bb_period, min_periods=bb_period).std().values
    bb_upper = bb_mid + bb_std * bb_stddev
    bb_lower = bb_mid - bb_std * bb_stddev

    kc_mid = pd.Series(closes).ewm(span=kc_period, adjust=False).mean().values
    kc_upper = kc_mid + kc_mult * atrs
    kc_lower = kc_mid - kc_mult * atrs

    is_squeeze = np.zeros(n, dtype=bool)
    for i in range(bb_period, n):
        if not np.isnan(bb_upper[i]) and not np.isnan(kc_upper[i]):
            if bb_upper[i] < kc_upper[i] and bb_lower[i] > kc_lower[i]:
                is_squeeze[i] = True

    # Breakout detection
    breakout = np.zeros(n, dtype=bool)
    breakout_dir: list[str] = [""] * n

    for i in range(1, n):
        if not is_consol[i - 1]:
            continue

        ch = consol_high[i - 1]
        cl = consol_low[i - 1]
        if np.isnan(ch) or np.isnan(cl):
            continue

        # Volume check for breakout
        consol_start = max(0, i - int(consol_bars[i - 1]))
        avg_consol_vol = np.mean(volumes[consol_start:i]) if consol_start < i else volumes[i]

        vol_ok = volumes[i] >= breakout_volume_mult * avg_consol_vol if avg_consol_vol > 0 else False

        if closes[i] > ch and vol_ok:
            breakout[i] = True
            breakout_dir[i] = "LONG"
        elif closes[i] < cl and vol_ok:
            breakout[i] = True
            breakout_dir[i] = "SHORT"

    df["is_consolidating"] = is_consol
    df["consolidation_high"] = consol_high
    df["consolidation_low"] = consol_low
    df["consolidation_bars"] = consol_bars
    df["is_squeeze"] = is_squeeze
    df["consolidation_breakout"] = breakout
    df["breakout_direction"] = breakout_dir

    return df
