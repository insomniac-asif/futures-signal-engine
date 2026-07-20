"""Fair Value Gap (FVG) Detector.

Identifies 3-candle FVG zones:
- Bullish FVG: candle 1 high < candle 3 low (gap up)
- Bearish FVG: candle 1 low > candle 3 high (gap down)
Tracks fill status, expiration (100 bars), and expired vs filled distinction.

Multi-timeframe support: detect_fvgs_mtf() resamples the base 5m DataFrame into
higher timeframes and runs detection on each, returning a dict of timeframe → zones.
find_mtf_confluence() identifies overlapping zones across timeframes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Resample cache: keyed by (instrument, timeframe) → (df_len, resampled_df)
# Only recomputed when df_len changes (new bars arrived).
# ---------------------------------------------------------------------------
_RESAMPLE_CACHE: dict[tuple[str, str], tuple[int, pd.DataFrame]] = {}

# Supported higher timeframes and their pandas resample aliases.
_MTF_ALIASES: dict[str, str] = {
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
}

# Weight multiplier per timeframe for signal scoring.
MTF_WEIGHT: dict[str, float] = {
    "5m":  1.0,
    "15m": 1.2,
    "30m": 1.4,
    "1h":  1.6,
    "2h":  1.8,
    "4h":  2.0,
}


@dataclass
class FVGZone:
    """A Fair Value Gap zone."""
    start_price: float
    end_price: float
    direction: str  # "BULLISH" or "BEARISH"
    timestamp: datetime
    bar_index: int
    filled: bool = False
    expired: bool = False
    fill_index: int | None = None
    timeframe: str = "5m"

    @property
    def size(self) -> float:
        """Size of the FVG zone in points."""
        return abs(self.end_price - self.start_price)

    @property
    def midpoint(self) -> float:
        """Midpoint of the FVG zone."""
        return (self.start_price + self.end_price) / 2


class ConfluenceRecord(NamedTuple):
    """Result entry from find_mtf_confluence()."""
    zone: FVGZone
    overlapping_timeframes: list[str]
    confluence_level: str  # "MTF_CONFLUENCE" or "STRONG_MTF_CONFLUENCE"


def detect_fvgs(
    df: pd.DataFrame,
    max_age: int = 100,
    timeframe: str = "5m",
) -> list[FVGZone]:
    """Detect Fair Value Gaps in OHLCV data.

    A bullish FVG forms when candle[i-2].high < candle[i].low — the gap
    between candle 1's high and candle 3's low represents unbalanced
    price action.

    Args:
        df: OHLCV DataFrame.
        max_age: FVGs older than this many bars expire.
        timeframe: Label for the timeframe of the data (e.g. "5m", "1h").
            Stored on every FVGZone returned.

    Returns:
        List of FVGZone objects with fill status updated.
    """
    highs = df["high"].values
    lows = df["low"].values
    zones: list[FVGZone] = []

    for i in range(2, len(df)):
        # Bullish FVG: candle[i-2] high < candle[i] low
        if highs[i - 2] < lows[i]:
            zones.append(FVGZone(
                start_price=float(highs[i - 2]),
                end_price=float(lows[i]),
                direction="BULLISH",
                timestamp=df.index[i],
                bar_index=i,
                timeframe=timeframe,
            ))

        # Bearish FVG: candle[i-2] low > candle[i] high
        if lows[i - 2] > highs[i]:
            zones.append(FVGZone(
                start_price=float(lows[i - 2]),
                end_price=float(highs[i]),
                direction="BEARISH",
                timestamp=df.index[i],
                bar_index=i,
                timeframe=timeframe,
            ))

    # Check fills and expiration
    for zone in zones:
        if zone.filled:
            continue

        for j in range(zone.bar_index + 2, len(df)):
            # Expire old FVGs
            if j - zone.bar_index > max_age:
                zone.expired = True
                zone.fill_index = j
                break

            # Check if price traded through the zone
            if zone.direction == "BULLISH":
                # Filled when price drops into the gap (low enters from above)
                if lows[j] <= zone.end_price:
                    zone.filled = True
                    zone.fill_index = j
                    break
            else:
                # Filled when price rises into the gap (high enters from below)
                if highs[j] >= zone.end_price:
                    zone.filled = True
                    zone.fill_index = j
                    break

    return zones


def add_fvg(df: pd.DataFrame, max_age: int = 100) -> pd.DataFrame:
    """Add FVG scalar columns to a DataFrame.

    Vectorized: processes each zone's active lifespan once instead of
    iterating all zones for every bar. O(zones × max_age) instead of
    O(n × zones).

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        max_age: FVGs older than this many bars expire.

    Returns:
        DataFrame with added scalar columns.
    """
    df = df.copy()
    zones = detect_fvgs(df, max_age)
    n = len(df)
    closes = df["close"].values

    nearest_bull = np.full(n, np.inf)
    nearest_bear = np.full(n, np.inf)
    in_bull = np.zeros(n, dtype=bool)
    in_bear = np.zeros(n, dtype=bool)
    bull_start = np.full(n, np.nan)
    bull_end = np.full(n, np.nan)
    bear_start = np.full(n, np.nan)
    bear_end = np.full(n, np.nan)

    for zone in zones:
        active_start = zone.bar_index + 1
        if zone.filled and zone.fill_index is not None:
            active_end = zone.fill_index
        elif zone.expired and zone.fill_index is not None:
            active_end = zone.fill_index
        else:
            active_end = min(zone.bar_index + max_age + 2, n)
        active_end = min(active_end, n)

        if active_start >= active_end:
            continue

        rng = slice(active_start, active_end)
        c = closes[rng]
        mid = zone.midpoint
        dists = np.abs(c - mid)

        if zone.direction == "BULLISH":
            better = dists < nearest_bull[rng]
            idx = np.where(better)[0]
            for j in idx:
                gi = active_start + j
                nearest_bull[gi] = dists[j]
                bull_start[gi] = zone.start_price
                bull_end[gi] = zone.end_price
            inside = (c >= zone.start_price) & (c <= zone.end_price)
            in_bull[active_start:active_end] |= inside
        else:
            better = dists < nearest_bear[rng]
            idx = np.where(better)[0]
            for j in idx:
                gi = active_start + j
                nearest_bear[gi] = dists[j]
                bear_start[gi] = zone.end_price
                bear_end[gi] = zone.start_price
            inside = (c >= zone.end_price) & (c <= zone.start_price)
            in_bear[active_start:active_end] |= inside

    nearest_bull[nearest_bull == np.inf] = np.nan
    nearest_bear[nearest_bear == np.inf] = np.nan

    df["fvg_nearest_bullish"] = nearest_bull
    df["fvg_nearest_bearish"] = nearest_bear
    df["fvg_in_bullish_zone"] = in_bull
    df["fvg_in_bearish_zone"] = in_bear
    df["fvg_bullish_zone_start"] = bull_start
    df["fvg_bullish_zone_end"] = bull_end
    df["fvg_bearish_zone_start"] = bear_start
    df["fvg_bearish_zone_end"] = bear_end

    return df


def _resample_ohlcv(
    df: pd.DataFrame,
    alias: str,
    instrument: str,
    tf_label: str,
) -> pd.DataFrame:
    """Resample an OHLCV DataFrame to a higher timeframe with caching.

    Uses a module-level dict keyed by (instrument, tf_label). The cached
    result is invalidated only when the source DataFrame length changes
    (i.e., new bars have arrived), avoiding expensive resampling on every
    scan cycle.

    Args:
        df: Base OHLCV DataFrame with a tz-aware DatetimeIndex.
        alias: Pandas resample offset string (e.g. ``"15min"``, ``"1h"``).
        instrument: Instrument symbol used as part of the cache key.
        tf_label: Human-readable timeframe label (e.g. ``"15m"``).

    Returns:
        Resampled OHLCV DataFrame. Returns an empty DataFrame if the
        source has fewer than 3 rows after resampling.
    """
    cache_key = (instrument, tf_label)
    current_len = len(df)
    cached = _RESAMPLE_CACHE.get(cache_key)
    if cached is not None and cached[0] == current_len:
        return cached[1]

    resampled = df.resample(alias).agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna(subset=["open", "close"])

    _RESAMPLE_CACHE[cache_key] = (current_len, resampled)
    return resampled


def detect_fvgs_mtf(
    df: pd.DataFrame,
    instrument: str = "ES",
    max_age: int = 100,
) -> dict[str, list[FVGZone]]:
    """Run FVG detection across multiple timeframes.

    Takes the base 5-minute DataFrame, resamples it to each of the
    supported higher timeframes (15m, 30m, 1h, 2h, 4h), runs
    ``detect_fvgs()`` on each, and returns all results. The 5m zones
    are also included so callers receive a complete picture.

    Resampled DataFrames are cached by ``(instrument, timeframe)`` and
    only recomputed when the source DataFrame length changes.

    Args:
        df: Base 5-minute OHLCV DataFrame with a tz-aware DatetimeIndex.
            Must contain columns: ``open``, ``high``, ``low``, ``close``,
            ``volume``.
        instrument: Instrument symbol used as the cache key (e.g. ``"ES"``).
        max_age: Passed through to ``detect_fvgs()`` as the expiry bar count.

    Returns:
        Dict mapping timeframe label → list of FVGZone objects.
        Keys: ``"5m"``, ``"15m"``, ``"30m"``, ``"1h"``, ``"2h"``, ``"4h"``.
        A timeframe entry is omitted if resampling produces fewer than 3 bars.
    """
    result: dict[str, list[FVGZone]] = {}

    # Base 5m detection (no resampling needed)
    base_zones = detect_fvgs(df, max_age=max_age, timeframe="5m")
    result["5m"] = base_zones

    # Higher timeframes
    for tf_label, alias in _MTF_ALIASES.items():
        resampled = _resample_ohlcv(df, alias, instrument, tf_label)
        if len(resampled) < 3:
            continue
        zones = detect_fvgs(resampled, max_age=max_age, timeframe=tf_label)
        result[tf_label] = zones

    return result


def find_mtf_confluence(
    zones_by_tf: dict[str, list[FVGZone]],
) -> list[ConfluenceRecord]:
    """Identify FVG zones that overlap across multiple timeframes.

    For each zone in every timeframe, checks whether any zones from
    OTHER timeframes share an overlapping price range AND the same
    direction (bullish vs bullish, bearish vs bearish). If 2 timeframes
    overlap the zone gets ``"MTF_CONFLUENCE"``; if 3 or more overlap it
    gets ``"STRONG_MTF_CONFLUENCE"``.

    Only active (not filled, not expired) zones are considered.

    Args:
        zones_by_tf: Dict returned by ``detect_fvgs_mtf()``.

    Returns:
        List of ``ConfluenceRecord`` namedtuples, one per zone that
        participates in cross-timeframe confluence. Zones with no
        overlap are omitted.
    """
    records: list[ConfluenceRecord] = []

    all_timeframes = list(zones_by_tf.keys())

    for tf, zones in zones_by_tf.items():
        for zone in zones:
            # Skip filled / expired zones — they are no longer actionable.
            if zone.filled or zone.expired:
                continue

            # Canonical price band (low, high) regardless of direction.
            z_lo = min(zone.start_price, zone.end_price)
            z_hi = max(zone.start_price, zone.end_price)

            overlapping: list[str] = []

            for other_tf, other_zones in zones_by_tf.items():
                if other_tf == tf:
                    continue
                for other in other_zones:
                    if other.filled or other.expired:
                        continue
                    if other.direction != zone.direction:
                        continue
                    o_lo = min(other.start_price, other.end_price)
                    o_hi = max(other.start_price, other.end_price)
                    # Overlap: ranges intersect (not merely touch)
                    if o_lo < z_hi and o_hi > z_lo:
                        overlapping.append(other_tf)
                        break  # One overlap per other timeframe is enough

            if not overlapping:
                continue

            n_tfs = len(overlapping)  # number of OTHER timeframes that overlap
            if n_tfs >= 2:
                level = "STRONG_MTF_CONFLUENCE"
            else:
                level = "MTF_CONFLUENCE"

            records.append(ConfluenceRecord(
                zone=zone,
                overlapping_timeframes=overlapping,
                confluence_level=level,
            ))

    return records
