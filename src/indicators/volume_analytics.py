"""Volume analytics for 1-min data — RVOL, delta proxy, CVD, volume profile,
VWAP, volume climax, and ICC (Institutional Candle Close).

Single entry point: add_volume_analytics(df, instrument)

All computation is vectorized (pandas/numpy). No row-by-row loops.
Requires session_tags to be applied first (needs trading_date column).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Tick sizes per instrument for volume profile bin discretization
TICK_SIZES = {"ES": 0.25, "NQ": 0.25, "GC": 0.10}
VALUE_AREA_PCT = 0.70  # 70% of volume defines the value area


def add_volume_analytics(df: pd.DataFrame, instrument: str = "ES") -> pd.DataFrame:
    """Add all volume analytics columns to a 1-min DataFrame.

    Requires: trading_date column from session_tags.add_session_tags().

    Adds: rvol, delta_proxy, cvd, prior_poc, prior_vah, prior_val,
          rolling_poc_5d, rolling_vah_5d, rolling_val_5d,
          vwap, vwap_upper_1, vwap_lower_1, vwap_upper_2, vwap_lower_2,
          volume_climax, icc_bull, icc_bear, icc_indecision
    """
    if df.empty:
        return df

    if "trading_date" not in df.columns:
        logger.warning("trading_date column missing — run add_session_tags first")
        return df

    df = _add_rvol(df)
    df = _add_delta_proxy(df)
    df = _add_session_volume_profile(df, instrument)
    df = _add_rolling_volume_profile(df, instrument)
    df = _add_vwap(df)
    df = _add_volume_climax(df)
    df = _add_icc(df)

    return df


# ── RVOL (Relative Volume) ───────────────────────────────────────

def _add_rvol(df: pd.DataFrame) -> pd.DataFrame:
    """RVOL = volume / 20-day rolling average for same minute-of-day.

    Groups by (day_of_week, minute_of_day), computes rolling 20-day mean
    within each group using transform for vectorized assignment.
    """
    minute_key = df.index.hour * 60 + df.index.minute
    dow = df.index.dayofweek

    # Create a composite group key for same time-slot across days
    group_key = dow * 10000 + minute_key

    # Within each time-slot group, compute rolling 20-period mean
    # (each "period" here is one occurrence = one trading day)
    avg_vol = (
        df.groupby(group_key)["volume"]
        .transform(lambda x: x.rolling(20, min_periods=3).mean())
    )

    df["rvol"] = np.where(avg_vol > 0, df["volume"] / avg_vol, 1.0)
    return df


# ── Delta Proxy + CVD ────────────────────────────────────────────

def _add_delta_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """Delta proxy = buy/sell pressure estimator from OHLC.

    Formula: ((close - low) / (high - low + eps)) * 2 - 1) * volume
    CVD = cumulative delta, reset per trading date.
    """
    bar_range = df["high"] - df["low"] + 1e-10
    buy_pressure = ((df["close"] - df["low"]) / bar_range) * 2.0 - 1.0
    df["delta_proxy"] = buy_pressure * df["volume"]

    # CVD: cumulative sum reset per trading date
    df["cvd"] = df.groupby("trading_date")["delta_proxy"].cumsum()

    return df


# ── Session Volume Profile (POC / VAH / VAL) ────────────────────

def _compute_volume_profile(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    tick_size: float,
) -> tuple[float, float, float]:
    """Compute POC, VAH, VAL from arrays of OHLCV data.

    Vectorized: bins prices into tick-sized buckets, sums volume per bucket,
    finds POC (max volume bucket), then expands outward for 70% value area.

    Returns (poc, vah, val). Returns (NaN, NaN, NaN) if insufficient data.
    """
    if len(closes) == 0 or np.all(volumes == 0):
        return np.nan, np.nan, np.nan

    price_min = float(np.nanmin(lows))
    price_max = float(np.nanmax(highs))

    if price_max <= price_min or tick_size <= 0:
        return np.nan, np.nan, np.nan

    # Create bins
    n_bins = int((price_max - price_min) / tick_size) + 1
    if n_bins > 50000:  # Safety: cap bins for extreme ranges
        n_bins = 50000
        tick_size = (price_max - price_min) / n_bins

    # Distribute each bar's volume across its price range
    # Simplified: assign full volume to the close price bin
    bin_indices = ((closes - price_min) / tick_size).astype(np.int32)
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    vol_at_price = np.zeros(n_bins, dtype=np.float64)
    np.add.at(vol_at_price, bin_indices, volumes)

    total_vol = vol_at_price.sum()
    if total_vol == 0:
        return np.nan, np.nan, np.nan

    # POC: bin with highest volume
    poc_bin = int(np.argmax(vol_at_price))
    poc = price_min + poc_bin * tick_size

    # Value Area: expand from POC until 70% of total volume captured
    target_vol = total_vol * VALUE_AREA_PCT
    va_vol = vol_at_price[poc_bin]
    lo_bin = poc_bin
    hi_bin = poc_bin

    while va_vol < target_vol and (lo_bin > 0 or hi_bin < n_bins - 1):
        # Compare volume one bin above vs one bin below, add the larger
        vol_above = vol_at_price[hi_bin + 1] if hi_bin < n_bins - 1 else 0
        vol_below = vol_at_price[lo_bin - 1] if lo_bin > 0 else 0

        if vol_above >= vol_below and hi_bin < n_bins - 1:
            hi_bin += 1
            va_vol += vol_at_price[hi_bin]
        elif lo_bin > 0:
            lo_bin -= 1
            va_vol += vol_at_price[lo_bin]
        else:
            hi_bin += 1
            va_vol += vol_at_price[hi_bin]

    vah = price_min + hi_bin * tick_size
    val = price_min + lo_bin * tick_size

    return poc, vah, val


def _add_session_volume_profile(df: pd.DataFrame, instrument: str) -> pd.DataFrame:
    """Compute per-session POC/VAH/VAL, forward-fill to NEXT session as prior_ columns."""
    tick_size = TICK_SIZES.get(instrument, 0.25)

    # Compute VP per trading date
    dates = df["trading_date"].unique()
    vp_data = {}

    for date in dates:
        mask = df["trading_date"] == date
        day_df = df[mask]
        poc, vah, val = _compute_volume_profile(
            day_df["high"].values,
            day_df["low"].values,
            day_df["close"].values,
            day_df["volume"].values.astype(np.float64),
            tick_size,
        )
        vp_data[date] = (poc, vah, val)

    # Build Series for each VP metric, shifted by 1 session (prior_)
    sorted_dates = sorted(vp_data.keys())
    prior_map = {}
    for i, date in enumerate(sorted_dates):
        if i > 0:
            prior_map[date] = vp_data[sorted_dates[i - 1]]
        else:
            prior_map[date] = (np.nan, np.nan, np.nan)

    # Assign via map
    td = df["trading_date"]
    df["prior_poc"] = td.map(lambda d: prior_map.get(d, (np.nan,))[0])
    df["prior_vah"] = td.map(lambda d: prior_map.get(d, (np.nan, np.nan))[1])
    df["prior_val"] = td.map(lambda d: prior_map.get(d, (np.nan, np.nan, np.nan))[2])

    return df


# ── Rolling 5-Day Volume Profile ────────────────────────────────

def _add_rolling_volume_profile(df: pd.DataFrame, instrument: str) -> pd.DataFrame:
    """Rolling 5-business-day volume profile. Computed once per session."""
    tick_size = TICK_SIZES.get(instrument, 0.25)
    dates = sorted(df["trading_date"].unique())

    rolling_vp = {}
    for i, date in enumerate(dates):
        # Look back 5 days (or fewer at start)
        start_idx = max(0, i - 4)
        window_dates = dates[start_idx:i + 1]

        mask = df["trading_date"].isin(window_dates)
        window_df = df[mask]

        poc, vah, val = _compute_volume_profile(
            window_df["high"].values,
            window_df["low"].values,
            window_df["close"].values,
            window_df["volume"].values.astype(np.float64),
            tick_size,
        )
        rolling_vp[date] = (poc, vah, val)

    td = df["trading_date"]
    df["rolling_poc_5d"] = td.map(lambda d: rolling_vp.get(d, (np.nan,))[0])
    df["rolling_vah_5d"] = td.map(lambda d: rolling_vp.get(d, (np.nan, np.nan))[1])
    df["rolling_val_5d"] = td.map(lambda d: rolling_vp.get(d, (np.nan, np.nan, np.nan))[2])

    return df


# ── Anchored VWAP ───────────────────────────────────────────────

def _add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """Session-anchored VWAP with +/-1 and +/-2 standard deviation bands.

    Resets at each trading date boundary.
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    tp_vol = typical_price * df["volume"]

    # Cumulative sums within each trading date using named Series
    tp_vol_named = tp_vol.rename("_tp_vol")
    vol_named = df["volume"].rename("_vol")
    temp = pd.DataFrame({"_tp_vol": tp_vol_named, "_vol": vol_named, "trading_date": df["trading_date"]})

    cum_tp_vol = temp.groupby("trading_date")["_tp_vol"].cumsum()
    cum_vol = temp.groupby("trading_date")["_vol"].cumsum()

    vwap = cum_tp_vol / cum_vol.replace(0, np.nan)
    df["vwap"] = vwap.values

    # Standard deviation bands
    # Variance: cumulative weighted variance of price around VWAP
    price_dev_sq = ((typical_price - vwap) ** 2) * df["volume"]
    price_dev_sq_named = price_dev_sq.rename("_dev_sq")
    temp["_dev_sq"] = price_dev_sq_named
    cum_dev_sq = temp.groupby("trading_date")["_dev_sq"].cumsum()
    variance = cum_dev_sq / cum_vol.replace(0, np.nan)
    std = np.sqrt(variance)

    df["vwap_upper_1"] = vwap + std
    df["vwap_lower_1"] = vwap - std
    df["vwap_upper_2"] = vwap + 2 * std
    df["vwap_lower_2"] = vwap - 2 * std

    return df


# ── Volume Climax Detection ─────────────────────────────────────

def _add_volume_climax(df: pd.DataFrame) -> pd.DataFrame:
    """Volume climax = extreme volume with small body relative to range.

    Criteria: volume > 2.5x RVOL average AND |close - open| / range < 0.3
    """
    if "rvol" not in df.columns:
        df["volume_climax"] = False
        return df

    bar_range = df["high"] - df["low"] + 1e-10
    body_ratio = (df["close"] - df["open"]).abs() / bar_range

    df["volume_climax"] = (df["rvol"] > 2.5) & (body_ratio < 0.3)

    return df


# ── ICC (Institutional Candle Close) ────────────────────────────

def _add_icc(df: pd.DataFrame) -> pd.DataFrame:
    """Institutional Candle Close — directional signal from large candles.

    An institutional candle has:
      - volume > 2x rolling 20-bar average
      - range > 1.5x ATR(14)

    Close position within the candle:
      - Upper third (>66.7%) = bullish ICC
      - Lower third (<33.3%) = bearish ICC
      - Middle third = indecision ICC
    """
    vol_avg = df["volume"].rolling(20, min_periods=5).mean()
    high_vol = df["volume"] > (2.0 * vol_avg)

    # ATR(14) — compute inline if not present
    if "atr" in df.columns:
        atr = df["atr"]
    else:
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=5).mean()

    bar_range = df["high"] - df["low"]
    big_range = bar_range > (1.5 * atr)

    institutional = high_vol & big_range

    # Close position within candle range
    close_pct = (df["close"] - df["low"]) / (bar_range + 1e-10)

    df["icc_bull"] = institutional & (close_pct > 0.667)
    df["icc_bear"] = institutional & (close_pct < 0.333)
    df["icc_indecision"] = institutional & (close_pct >= 0.333) & (close_pct <= 0.667)

    return df
