"""Volume Profile — POC, VAH, VAL identification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class VolumeProfile:
    """Volume profile results for a session.

    Attributes:
        poc: Point of Control — price level with highest volume.
        vah: Value Area High — upper bound of 70% volume area.
        val: Value Area Low — lower bound of 70% volume area.
        profile: Full volume-at-price histogram as a Series.
    """
    poc: float
    vah: float
    val: float
    profile: pd.Series


def calculate_volume_profile(
    df: pd.DataFrame,
    n_bins: int = 50,
    value_area_pct: float = 0.70,
) -> VolumeProfile:
    """Calculate volume profile (POC, VAH, VAL) for a set of bars.

    Distributes each bar's volume across the price range (low to high)
    to build a volume-at-price histogram.

    Args:
        df: OHLCV DataFrame for the session/period to profile.
        n_bins: Number of price bins for the histogram.
        value_area_pct: Percentage of total volume for the value area (default 70%).

    Returns:
        VolumeProfile with POC, VAH, VAL, and the full histogram.
    """
    price_min = float(df["low"].min())
    price_max = float(df["high"].max())

    if price_min == price_max:
        return VolumeProfile(
            poc=price_min,
            vah=price_max,
            val=price_min,
            profile=pd.Series([df["volume"].sum()], index=[price_min]),
        )

    bin_edges = np.linspace(price_min, price_max, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    vol_at_price = np.zeros(n_bins)

    for _, row in df.iterrows():
        bar_low, bar_high, bar_vol = row["low"], row["high"], row["volume"]
        # Find bins that overlap with this bar's range
        mask = (bin_edges[1:] > bar_low) & (bin_edges[:-1] < bar_high)
        n_overlap = mask.sum()
        if n_overlap > 0:
            vol_at_price[mask] += bar_vol / n_overlap

    profile = pd.Series(vol_at_price, index=bin_centers)

    # POC = price level with highest volume
    poc = float(profile.idxmax())

    # Value area: expand from POC until value_area_pct of total volume
    total_vol = profile.sum()
    target_vol = total_vol * value_area_pct

    poc_idx = profile.values.argmax()
    low_idx = poc_idx
    high_idx = poc_idx
    area_vol = profile.iloc[poc_idx]

    while area_vol < target_vol and (low_idx > 0 or high_idx < len(profile) - 1):
        vol_below = profile.iloc[low_idx - 1] if low_idx > 0 else 0
        vol_above = profile.iloc[high_idx + 1] if high_idx < len(profile) - 1 else 0

        if vol_below >= vol_above and low_idx > 0:
            low_idx -= 1
            area_vol += profile.iloc[low_idx]
        elif high_idx < len(profile) - 1:
            high_idx += 1
            area_vol += profile.iloc[high_idx]
        else:
            low_idx -= 1
            area_vol += profile.iloc[low_idx]

    val = float(profile.index[low_idx])
    vah = float(profile.index[high_idx])

    return VolumeProfile(poc=poc, vah=vah, val=val, profile=profile)


def add_session_volume_profile(
    df: pd.DataFrame,
    n_bins: int = 50,
    value_area_pct: float = 0.70,
) -> pd.DataFrame:
    """Add POC, VAH, VAL columns based on rolling daily volume profile.

    Calculates volume profile for each day and broadcasts POC/VAH/VAL
    to all bars of that day.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        n_bins: Number of price bins.
        value_area_pct: Value area percentage.

    Returns:
        DataFrame with added 'poc', 'vah', 'val' columns.
    """
    df = df.copy()
    df["poc"] = np.nan
    df["vah"] = np.nan
    df["val"] = np.nan

    for day, group in df.groupby(df.index.date):
        vp = calculate_volume_profile(group, n_bins, value_area_pct)
        df.loc[group.index, "poc"] = vp.poc
        df.loc[group.index, "vah"] = vp.vah
        df.loc[group.index, "val"] = vp.val

    return df
