"""Liquidity Map — equal highs/lows, liquidity sweeps, liquidity pools.

Identifies:
- Equal highs/lows (2+ swing points within 0.1 ATR = liquidity pool)
- Liquidity sweeps: price pierces a swing level and closes back
- Pools above and below current price
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from src.indicators.market_structure import find_swing_highs, find_swing_lows, SwingPoint


@dataclass
class LiquidityPool:
    """A cluster of equal highs or lows where stops likely reside."""
    price: float
    direction: str  # "ABOVE" or "BELOW"
    touch_count: int
    timestamps: list[datetime]


@dataclass
class LiquiditySweep:
    """A detected liquidity sweep event."""
    timestamp: datetime
    price: float
    direction: str  # "BULLISH" (swept lows, reversed up) or "BEARISH" (swept highs, reversed down)
    swept_level: float
    bar_index: int


def find_liquidity_pools(
    swing_highs: list[SwingPoint],
    swing_lows: list[SwingPoint],
    atr_val: float,
    tolerance_atr: float = 0.1,
    min_touches: int = 2,
) -> list[LiquidityPool]:
    """Find liquidity pools from equal highs/lows.

    Args:
        swing_highs: List of swing high points.
        swing_lows: List of swing low points.
        atr_val: Current ATR value for tolerance calculation.
        tolerance_atr: Swing points within this * ATR are considered equal.
        min_touches: Minimum touches to form a pool.

    Returns:
        List of LiquidityPool objects.
    """
    pools: list[LiquidityPool] = []
    tolerance = tolerance_atr * atr_val if atr_val > 0 else 1.0

    # Cluster equal highs
    used_h: set[int] = set()
    for i, sh in enumerate(swing_highs):
        if i in used_h:
            continue
        cluster = [sh]
        used_h.add(i)
        for j in range(i + 1, len(swing_highs)):
            if j in used_h:
                continue
            if abs(swing_highs[j].price - sh.price) <= tolerance:
                cluster.append(swing_highs[j])
                used_h.add(j)
        if len(cluster) >= min_touches:
            avg_price = sum(s.price for s in cluster) / len(cluster)
            pools.append(LiquidityPool(
                price=avg_price,
                direction="ABOVE",
                touch_count=len(cluster),
                timestamps=[s.timestamp for s in cluster],
            ))

    # Cluster equal lows
    used_l: set[int] = set()
    for i, sl in enumerate(swing_lows):
        if i in used_l:
            continue
        cluster = [sl]
        used_l.add(i)
        for j in range(i + 1, len(swing_lows)):
            if j in used_l:
                continue
            if abs(swing_lows[j].price - sl.price) <= tolerance:
                cluster.append(swing_lows[j])
                used_l.add(j)
        if len(cluster) >= min_touches:
            avg_price = sum(s.price for s in cluster) / len(cluster)
            pools.append(LiquidityPool(
                price=avg_price,
                direction="BELOW",
                touch_count=len(cluster),
                timestamps=[s.timestamp for s in cluster],
            ))

    return pools


def detect_sweeps(
    df: pd.DataFrame,
    swing_highs: list[SwingPoint],
    swing_lows: list[SwingPoint],
    swing_lookback: int = 5,
    max_search_bars: int = 100,
    volume_spike: float = 1.2,
) -> list[LiquiditySweep]:
    """Detect liquidity sweep events using vectorized numpy operations.

    A sweep: price pierces past a confirmed swing level, then closes back
    on the original side in the same bar (single-bar sweep).

    Args:
        df: OHLCV DataFrame.
        swing_highs: List of swing highs.
        swing_lows: List of swing lows.
        swing_lookback: Lookback used for swing detection.
        max_search_bars: How far forward to search for a sweep.
        volume_spike: Volume on sweep bar must exceed this × rolling average.

    Returns:
        List of LiquiditySweep objects.
    """
    sweeps: list[LiquiditySweep] = []
    n = len(df)
    if n == 0:
        return sweeps

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    volumes = df["volume"].values
    avg_vol = pd.Series(volumes).rolling(20, min_periods=5).mean().values

    for sh in swing_highs:
        s = sh.index + swing_lookback + 1
        e = min(sh.index + max_search_bars, n)
        if s >= e:
            continue
        h_slice = highs[s:e]
        c_slice = closes[s:e]
        v_slice = volumes[s:e]
        av_slice = avg_vol[s:e]
        # Single-bar sweep: high pierces above AND close reclaims below
        mask = (h_slice > sh.price) & (c_slice < sh.price)
        safe_av = np.where(av_slice > 0, av_slice, 1.0)
        mask &= (v_slice / safe_av) >= volume_spike
        if mask.any():
            j = int(np.argmax(mask))
            gi = s + j
            sweeps.append(LiquiditySweep(
                timestamp=df.index[gi],
                price=float(highs[gi]),
                direction="BEARISH",
                swept_level=sh.price,
                bar_index=gi,
            ))

    for sl in swing_lows:
        s = sl.index + swing_lookback + 1
        e = min(sl.index + max_search_bars, n)
        if s >= e:
            continue
        l_slice = lows[s:e]
        c_slice = closes[s:e]
        v_slice = volumes[s:e]
        av_slice = avg_vol[s:e]
        mask = (l_slice < sl.price) & (c_slice > sl.price)
        safe_av = np.where(av_slice > 0, av_slice, 1.0)
        mask &= (v_slice / safe_av) >= volume_spike
        if mask.any():
            j = int(np.argmax(mask))
            gi = s + j
            sweeps.append(LiquiditySweep(
                timestamp=df.index[gi],
                price=float(lows[gi]),
                direction="BULLISH",
                swept_level=sl.price,
                bar_index=gi,
            ))

    return sweeps


def add_liquidity_zones(
    df: pd.DataFrame,
    swing_lookback: int = 5,
) -> pd.DataFrame:
    """Add liquidity zone columns to a DataFrame.

    Args:
        df: OHLCV DataFrame with 'atr' column recommended.
        swing_lookback: Lookback for swing point detection.

    Returns:
        DataFrame with added scalar columns:
        liq_nearest_pool_above, liq_nearest_pool_below (distance),
        liq_pools_above_count, liq_pools_below_count (int),
        liq_sweep_detected, liq_sweep_direction, liq_sweep_level.
    """
    df = df.copy()
    n = len(df)

    swing_highs = find_swing_highs(df, swing_lookback)
    swing_lows = find_swing_lows(df, swing_lookback)

    atr_val = df["atr"].dropna().iloc[-1] if "atr" in df.columns and not df["atr"].dropna().empty else 1.0
    pools = find_liquidity_pools(swing_highs, swing_lows, atr_val)
    sweeps = detect_sweeps(df, swing_highs, swing_lows, swing_lookback=swing_lookback)

    # Build scalar columns — vectorized using numpy broadcasting
    nearest_above = np.full(n, np.nan)
    nearest_below = np.full(n, np.nan)
    count_above = np.zeros(n, dtype=int)
    count_below = np.zeros(n, dtype=int)
    sweep_detected = np.zeros(n, dtype=bool)
    sweep_direction: list[str] = [""] * n
    sweep_level = np.full(n, np.nan)

    closes = df["close"].values
    if pools:
        pool_prices = np.array([p.price for p in pools])
        diffs = pool_prices[np.newaxis, :] - closes[:, np.newaxis]  # (N, P)
        above_mask = diffs > 0
        below_mask = diffs <= 0
        count_above = above_mask.sum(axis=1).astype(int)
        count_below = below_mask.sum(axis=1).astype(int)
        diffs_above = np.where(above_mask, diffs, np.inf)
        nearest_above = diffs_above.min(axis=1)
        nearest_above[nearest_above == np.inf] = np.nan
        diffs_below = np.where(below_mask, -diffs, np.inf)
        nearest_below = diffs_below.min(axis=1)
        nearest_below[nearest_below == np.inf] = np.nan

    for sw in sweeps:
        idx = sw.bar_index
        if 0 <= idx < n:
            sweep_detected[idx] = True
            sweep_direction[idx] = sw.direction
            sweep_level[idx] = sw.swept_level

    df["liq_nearest_pool_above"] = nearest_above
    df["liq_nearest_pool_below"] = nearest_below
    df["liq_pools_above_count"] = count_above
    df["liq_pools_below_count"] = count_below
    df["liq_sweep_detected"] = sweep_detected
    df["liq_sweep_direction"] = sweep_direction
    df["liq_sweep_level"] = sweep_level

    return df
