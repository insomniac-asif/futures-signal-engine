"""Multi-scale FVG engine — detects Fair Value Gaps at 1-min native and
aggregated scales (5, 15, 30, 60, 120, 240 min).

Single entry point: add_multi_scale_fvg(df)

Tracks FVG state (filled, age, tested), computes multi-scale confluence,
and detects Inverse FVGs (polarity flips). All vectorized where possible.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Scales for FVG detection (minutes)
FVG_SCALES = [1, 5, 15, 30, 60, 120, 240]

# Max active (unfilled) FVGs tracked per scale per direction
MAX_ACTIVE_FVGS = 5

# FVG fill threshold (50% of gap must be revisited)
FILL_PCT = 0.50


def add_multi_scale_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """Add all multi-scale FVG columns to a 1-min DataFrame.

    Adds per scale S: fvg_bull_{S}m, fvg_bear_{S}m,
        fvg_top_{S}m, fvg_bottom_{S}m,
        fvg_{S}_in_bull_zone, fvg_{S}_in_bear_zone,
        fvg_{S}_nearest_bull_dist, fvg_{S}_nearest_bear_dist,
        ifvg_bull_{S}m, ifvg_bear_{S}m

    Plus: fvg_confluence_bull, fvg_confluence_bear
    """
    if df.empty or len(df) < 10:
        return df

    for scale in FVG_SCALES:
        if scale == 1:
            df = _detect_native_fvg(df)
        else:
            df = _detect_aggregated_fvg(df, scale)

    df = _track_fvg_state(df)
    df = _compute_confluence(df)

    return df


# ── 1-Min Native FVG Detection ──────────────────────────────────

def _detect_native_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """Standard 3-candle FVG on raw 1-min bars.

    Bullish FVG: bar[i-2].high < bar[i].low  (gap up unfilled)
    Bearish FVG: bar[i-2].low > bar[i].high  (gap down unfilled)
    """
    high = df["high"]
    low = df["low"]

    # Bullish: candle 2 bars ago high < current candle low
    bull_fvg = high.shift(2) < low
    # Bearish: candle 2 bars ago low > current candle high
    bear_fvg = low.shift(2) > high

    df["fvg_bull_1m"] = bull_fvg.fillna(False)
    df["fvg_bear_1m"] = bear_fvg.fillna(False)

    # FVG zone boundaries
    df["fvg_top_1m"] = np.where(bull_fvg, low, np.where(bear_fvg, low.shift(2), np.nan))
    df["fvg_bottom_1m"] = np.where(bull_fvg, high.shift(2), np.where(bear_fvg, high, np.nan))

    return df


# ── Aggregated-Scale FVG Detection ──────────────────────────────

def _detect_aggregated_fvg(df: pd.DataFrame, scale: int) -> pd.DataFrame:
    """Detect FVGs on non-overlapping aggregated bars, map back to 1-min.

    Aggregates S consecutive 1-min bars into synthetic OHLCV,
    aligned to clean boundaries within each trading date.
    """
    suffix = f"{scale}m"

    # Build aggregated bars using resample (aligned to trading date groups)
    if "trading_date" in df.columns:
        # Group by trading date, then resample within each group
        agg_frames = []
        for date, group in df.groupby("trading_date"):
            resampled = group.resample(f"{scale}min").agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }).dropna(subset=["open"])
            agg_frames.append(resampled)

        if not agg_frames:
            df[f"fvg_bull_{suffix}"] = False
            df[f"fvg_bear_{suffix}"] = False
            df[f"fvg_top_{suffix}"] = np.nan
            df[f"fvg_bottom_{suffix}"] = np.nan
            return df

        agg = pd.concat(agg_frames)
    else:
        agg = df.resample(f"{scale}min").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna(subset=["open"])

    if len(agg) < 3:
        df[f"fvg_bull_{suffix}"] = False
        df[f"fvg_bear_{suffix}"] = False
        df[f"fvg_top_{suffix}"] = np.nan
        df[f"fvg_bottom_{suffix}"] = np.nan
        return df

    # Detect FVGs on aggregated bars
    bull_fvg = agg["high"].shift(2) < agg["low"]
    bear_fvg = agg["low"].shift(2) > agg["high"]

    fvg_top = np.where(bull_fvg, agg["low"], np.where(bear_fvg, agg["low"].shift(2), np.nan))
    fvg_bottom = np.where(bull_fvg, agg["high"].shift(2), np.where(bear_fvg, agg["high"], np.nan))

    agg_result = pd.DataFrame({
        f"fvg_bull_{suffix}": bull_fvg.fillna(False),
        f"fvg_bear_{suffix}": bear_fvg.fillna(False),
        f"fvg_top_{suffix}": fvg_top,
        f"fvg_bottom_{suffix}": fvg_bottom,
    }, index=agg.index)

    # Map back to 1-min timeline using forward-fill (merge_asof)
    df = pd.merge_asof(
        df,
        agg_result,
        left_index=True,
        right_index=True,
        direction="backward",
    )

    return df


# ── FVG State Tracking + Zone Presence ──────────────────────────

def _track_fvg_state(df: pd.DataFrame) -> pd.DataFrame:
    """Track active FVGs and compute zone presence + distance columns.

    For each scale: maintains up to MAX_ACTIVE_FVGS unfilled per direction.
    Checks fill status (price revisits 50%+ of gap).
    Outputs: in_bull_zone, in_bear_zone, nearest_dist columns.
    Also detects IFVGs (Inverse FVGs — filled FVGs that flip polarity).
    """
    close = df["close"].values
    n = len(df)

    for scale in FVG_SCALES:
        suffix = f"{scale}m" if scale > 1 else "1m"

        bull_col = f"fvg_bull_{suffix}"
        bear_col = f"fvg_bear_{suffix}"
        top_col = f"fvg_top_{suffix}"
        bot_col = f"fvg_bottom_{suffix}"

        if bull_col not in df.columns:
            continue

        bull_flags = df[bull_col].values.astype(bool)
        bear_flags = df[bear_col].values.astype(bool)
        tops = df[top_col].values.astype(float)
        bots = df[bot_col].values.astype(float)

        in_bull = np.zeros(n, dtype=bool)
        in_bear = np.zeros(n, dtype=bool)
        near_bull = np.full(n, np.nan)
        near_bear = np.full(n, np.nan)
        ifvg_bull = np.zeros(n, dtype=bool)
        ifvg_bear = np.zeros(n, dtype=bool)

        # Active FVG tracking: list of (top, bottom, direction)
        active_bull: list[tuple[float, float]] = []
        active_bear: list[tuple[float, float]] = []

        for i in range(n):
            c = close[i]

            # Register new FVGs
            if bull_flags[i] and not np.isnan(tops[i]):
                active_bull.append((tops[i], bots[i]))
                if len(active_bull) > MAX_ACTIVE_FVGS:
                    active_bull.pop(0)

            if bear_flags[i] and not np.isnan(tops[i]):
                active_bear.append((tops[i], bots[i]))
                if len(active_bear) > MAX_ACTIVE_FVGS:
                    active_bear.pop(0)

            # Check zone presence + fill status for bullish FVGs
            remaining_bull = []
            for top, bot in active_bull:
                mid = (top + bot) / 2.0
                fill_level = bot + (top - bot) * FILL_PCT

                if c <= fill_level:
                    # Filled — check if IFVG (price continued through)
                    if c < bot:
                        ifvg_bear[i] = True  # Bullish FVG flipped to bearish
                    continue  # Remove from active
                remaining_bull.append((top, bot))

                if bot <= c <= top:
                    in_bull[i] = True
                dist = abs(c - mid)
                if np.isnan(near_bull[i]) or dist < near_bull[i]:
                    near_bull[i] = dist

            active_bull = remaining_bull

            # Same for bearish FVGs
            remaining_bear = []
            for top, bot in active_bear:
                mid = (top + bot) / 2.0
                fill_level = top - (top - bot) * FILL_PCT

                if c >= fill_level:
                    if c > top:
                        ifvg_bull[i] = True  # Bearish FVG flipped to bullish
                    continue
                remaining_bear.append((top, bot))

                if bot <= c <= top:
                    in_bear[i] = True
                dist = abs(c - mid)
                if np.isnan(near_bear[i]) or dist < near_bear[i]:
                    near_bear[i] = dist

            active_bear = remaining_bear

        df[f"fvg_{suffix}_in_bull_zone"] = in_bull
        df[f"fvg_{suffix}_in_bear_zone"] = in_bear
        df[f"fvg_{suffix}_nearest_bull_dist"] = near_bull
        df[f"fvg_{suffix}_nearest_bear_dist"] = near_bear
        df[f"ifvg_bull_{suffix}"] = ifvg_bull
        df[f"ifvg_bear_{suffix}"] = ifvg_bear

    return df


# ── Multi-Scale FVG Confluence ──────────────────────────────────

def _compute_confluence(df: pd.DataFrame) -> pd.DataFrame:
    """Count how many scales have active FVG zones at each bar."""
    bull_count = np.zeros(len(df), dtype=np.int8)
    bear_count = np.zeros(len(df), dtype=np.int8)

    for scale in FVG_SCALES:
        suffix = f"{scale}m" if scale > 1 else "1m"
        bull_col = f"fvg_{suffix}_in_bull_zone"
        bear_col = f"fvg_{suffix}_in_bear_zone"

        if bull_col in df.columns:
            bull_count += df[bull_col].values.astype(np.int8)
        if bear_col in df.columns:
            bear_count += df[bear_col].values.astype(np.int8)

    df["fvg_confluence_bull"] = bull_count
    df["fvg_confluence_bear"] = bear_count

    return df
