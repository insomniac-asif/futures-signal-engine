"""Orderflow context indicators — balance/imbalance, delta proxy, absorption, POC zone.

These are pure context columns added to a DataFrame.  No strategy logic lives here.
TheBrain reads these columns in _score_orderflow() to boost/suppress signals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


_LOOKBACK = 20           # bars for all rolling computations
_BALANCE_VOL_PCT = 0.70  # 70% of volume within 30% of range = BALANCED
_BALANCE_RANGE_PCT = 0.30
_ABSORPTION_VOL_MULT = 1.5   # volume > 1.5x avg
_ABSORPTION_BODY_MAX = 0.30  # body < 30% of range


def add_orderflow_context(df: pd.DataFrame) -> pd.DataFrame:
    """Add orderflow context columns to an OHLCV DataFrame.

    Columns added:
        balance_state   : str  — "BALANCED" | "IMBALANCED"
        delta_proxy     : float — per-bar signed volume pressure
        cumulative_delta: float — rolling sum of delta_proxy (last 20 bars)
        absorption      : bool  — high-volume small-body bar (large player absorbing)
        price_vs_poc    : str  — "ABOVE_POC" | "BELOW_POC" | "AT_POC"

    Args:
        df: OHLCV DataFrame with columns: open, high, low, close, volume.
            Optionally already contains 'poc' column from add_session_volume_profile().

    Returns:
        DataFrame with the five new columns appended.  All operations are
        vectorised; the original DataFrame is not mutated.
    """
    df = df.copy()

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # ── 1. Delta proxy ──────────────────────────────────────────────
    # Positive when bullish candle, negative when bearish.
    # Magnitude scales with the body-to-range ratio (a doji adds little delta).
    bar_range = (high - low).replace(0, np.nan)
    body = close - open_
    delta_proxy = volume * body / bar_range
    # Fill NaN (zero-range bars) with 0
    delta_proxy = delta_proxy.fillna(0.0)
    df["delta_proxy"] = delta_proxy

    # ── 2. Cumulative delta (rolling 20 bars) ───────────────────────
    df["cumulative_delta"] = delta_proxy.rolling(_LOOKBACK, min_periods=1).sum()

    # ── 3. Balance state ────────────────────────────────────────────
    # For each bar, look at the last 20 bars and check whether 70%+ of
    # total volume falls within the central 30% of the price range.
    balance_arr = _compute_balance_state(high, low, volume, _LOOKBACK,
                                         _BALANCE_VOL_PCT, _BALANCE_RANGE_PCT)
    df["balance_state"] = balance_arr

    # ── 4. Absorption ───────────────────────────────────────────────
    avg_vol = volume.rolling(_LOOKBACK, min_periods=1).mean()
    high_vol = volume > (avg_vol * _ABSORPTION_VOL_MULT)
    body_ratio = body.abs() / bar_range.fillna(1.0)
    small_body = body_ratio < _ABSORPTION_BODY_MAX
    df["absorption"] = (high_vol & small_body).astype(bool)

    # ── 5. Price vs POC ─────────────────────────────────────────────
    df["price_vs_poc"] = _compute_price_vs_poc(df, close, high, low, volume)

    return df


# ── Internal helpers ───────────────────────────────────────────────

def _compute_balance_state(
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    lookback: int,
    vol_pct: float,
    range_pct: float,
) -> pd.Series:
    """Compute BALANCED / IMBALANCED for each bar over a rolling window.

    Vectorised using numpy rolling via a list comprehension on windows.
    O(n * lookback) — acceptable for typical intraday DataFrame sizes.

    Args:
        high, low, volume: Series aligned on the same index.
        lookback: Number of bars in the rolling window.
        vol_pct: Fraction of total volume that must be in the central zone.
        range_pct: Fraction of the total range that defines the central zone.

    Returns:
        Series of strings: "BALANCED" or "IMBALANCED".
    """
    n = len(high)
    result = np.empty(n, dtype=object)

    high_arr = high.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    vol_arr = volume.to_numpy(dtype=float)

    for i in range(n):
        start = max(0, i - lookback + 1)
        h = high_arr[start : i + 1]
        lo = low_arr[start : i + 1]
        v = vol_arr[start : i + 1]

        total_range = h.max() - lo.min()
        total_vol = v.sum()

        if total_range <= 0 or total_vol <= 0:
            result[i] = "BALANCED"
            continue

        # Central zone: middle `range_pct` of the total range
        mid = (h.max() + lo.min()) / 2.0
        half_zone = total_range * range_pct / 2.0
        zone_lo = mid - half_zone
        zone_hi = mid + half_zone

        # Approximate each bar's volume contribution to the zone by overlap ratio
        overlap = np.maximum(0.0, np.minimum(h, zone_hi) - np.maximum(lo, zone_lo))
        bar_range = h - lo
        # Avoid division by zero for single-tick bars
        safe_range = np.where(bar_range > 0, bar_range, total_range * 0.001)
        zone_vol = np.sum(v * overlap / safe_range)

        result[i] = "BALANCED" if (zone_vol / total_vol) >= vol_pct else "IMBALANCED"

    return pd.Series(result, index=high.index, name="balance_state")


def _compute_price_vs_poc(
    df: pd.DataFrame,
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """Classify each bar's close relative to the Point of Control.

    Uses the existing 'poc' column if present (from add_session_volume_profile).
    Otherwise approximates POC from the rolling 20-bar volume-weighted price.

    Args:
        df: Full DataFrame (checked for 'poc' column).
        close, high, low, volume: Aligned Series.

    Returns:
        Series of strings: "ABOVE_POC" | "BELOW_POC" | "AT_POC".
        AT_POC = within 0.1% of POC.
    """
    if "poc" in df.columns and df["poc"].notna().any():
        poc = df["poc"]
    else:
        # Approximate: volume-weighted midpoint of last 20 bars
        mid = (high + low) / 2.0
        rolling_vwap = (mid * volume).rolling(_LOOKBACK, min_periods=1).sum() / \
                       volume.rolling(_LOOKBACK, min_periods=1).sum().replace(0, np.nan)
        poc = rolling_vwap.fillna(mid)

    at_tol = poc * 0.001  # 0.1% tolerance for AT_POC

    conditions = [
        (close - poc).abs() <= at_tol,
        close > poc,
    ]
    choices = ["AT_POC", "ABOVE_POC"]
    result = np.select(conditions, choices, default="BELOW_POC")
    return pd.Series(result, index=close.index, name="price_vs_poc")
