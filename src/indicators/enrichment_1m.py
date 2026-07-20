"""1-Minute enrichment pipeline — single entry point for all new modules.

enrich_dataframe(df, instrument) takes raw 1-min OHLCV and returns the
DataFrame with ~120+ new columns: session tags, killzones, premium/discount,
volume analytics, ICC, multi-scale fractals, CHoCH/BoS, order blocks,
breaker blocks, equal H/L, multi-scale FVGs, IFVGs, and ICT confluence.

All backward-compatible with the existing 5-min pipeline.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def enrich_dataframe(df: pd.DataFrame, instrument: str = "ES") -> pd.DataFrame:
    """Add ALL 1-min native enrichment columns. Single entry point.

    Args:
        df: DataFrame with DatetimeIndex, columns: open, high, low, close, volume.
        instrument: ES, NQ, or GC — affects tick sizes, session boundaries.

    Returns:
        DataFrame with ~120+ new columns added.
    """
    if df.empty:
        return df

    from src.indicators.session_tags import add_session_tags
    from src.indicators.volume_analytics import add_volume_analytics
    from src.indicators.multi_scale_swings import add_multi_scale_swings
    from src.indicators.multi_scale_fvg import add_multi_scale_fvg

    df = add_session_tags(df, instrument)
    df = add_volume_analytics(df, instrument)
    df = add_multi_scale_swings(df, instrument)
    df = add_multi_scale_fvg(df)
    df = add_ict_confluence(df)

    # Defragment the DataFrame after adding many columns
    df = df.copy()

    return df


def add_ict_confluence(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ICT master confluence counters.

    Counts how many ICT concepts vote bullish/bearish at each bar:
    - CHoCH/BoS direction across scales
    - FVG zone presence
    - Order block zone presence
    - Breaker block zone presence
    - Premium/discount alignment
    - Killzone active
    - ICC direction
    - Equal highs/lows nearby
    - Volume climax

    Output: ict_confluence_bull, ict_confluence_bear (int, 0-9+)
    """
    n = len(df)
    bull = np.zeros(n, dtype=np.int8)
    bear = np.zeros(n, dtype=np.int8)

    # 1. Multi-scale structure direction (any scale trending)
    from src.indicators.multi_scale_swings import FRACTAL_SCALES
    for scale in FRACTAL_SCALES:
        col = f"structure_dir_{scale}"
        if col in df.columns:
            vals = df[col].values
            bull += (vals > 0).astype(np.int8)
            bear += (vals < 0).astype(np.int8)
            break  # Use largest scale only to avoid over-counting

    # 2. CHoCH events (any scale, recent — check last bar only)
    for scale in FRACTAL_SCALES:
        cb = f"choch_bull_{scale}"
        cr = f"choch_bear_{scale}"
        if cb in df.columns:
            bull += df[cb].values.astype(np.int8)
            bear += df[cr].values.astype(np.int8)

    # 3. FVG confluence (already computed)
    if "fvg_confluence_bull" in df.columns:
        bull += (df["fvg_confluence_bull"].values > 0).astype(np.int8)
    if "fvg_confluence_bear" in df.columns:
        bear += (df["fvg_confluence_bear"].values > 0).astype(np.int8)

    # 4. Order block zones
    if "in_ob_bull" in df.columns:
        bull += df["in_ob_bull"].values.astype(np.int8)
    if "in_ob_bear" in df.columns:
        bear += df["in_ob_bear"].values.astype(np.int8)

    # 5. Breaker block zones
    if "in_breaker_bull" in df.columns:
        bull += df["in_breaker_bull"].values.astype(np.int8)
    if "in_breaker_bear" in df.columns:
        bear += df["in_breaker_bear"].values.astype(np.int8)

    # 6. Premium/discount alignment (longs in discount, shorts in premium)
    if "premium_discount" in df.columns:
        bull += (df["premium_discount"].values == "DISCOUNT").astype(np.int8)
        bear += (df["premium_discount"].values == "PREMIUM").astype(np.int8)

    # 7. Killzone active (boosts both directions — setup quality)
    if "in_killzone" in df.columns:
        kz = df["in_killzone"].values.astype(np.int8)
        bull += kz
        bear += kz

    # 8. ICC direction
    if "icc_bull" in df.columns:
        bull += df["icc_bull"].values.astype(np.int8)
    if "icc_bear" in df.columns:
        bear += df["icc_bear"].values.astype(np.int8)

    # 9. Volume climax (directional neutral — boosts both, signals reversal zone)
    if "volume_climax" in df.columns:
        vc = df["volume_climax"].values.astype(np.int8)
        bull += vc
        bear += vc

    df["ict_confluence_bull"] = bull
    df["ict_confluence_bear"] = bear

    return df
