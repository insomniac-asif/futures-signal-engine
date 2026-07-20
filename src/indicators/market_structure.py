"""Market Structure Tracker — swing highs/lows, BOS, CHoCH.

Identifies:
- Swing highs/lows using N-bar pivot logic
- Break of Structure (BOS): trend continuation confirmation
- Change of Character (CHoCH): trend reversal signal
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class SwingPoint:
    """A swing high or low point."""
    timestamp: datetime
    price: float
    type: str  # "HIGH" or "LOW"
    index: int


@dataclass
class StructureEvent:
    """A BOS or CHoCH event."""
    timestamp: datetime
    price: float
    event_type: str  # "BOS" or "CHOCH"
    direction: str  # "BULLISH" or "BEARISH"
    index: int


def find_swing_highs(df: pd.DataFrame, lookback: int = 5) -> list[SwingPoint]:
    """Find swing highs using rolling max comparison (vectorized).

    A swing high is a bar whose high is the max of the surrounding
    2*lookback+1 bars.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        lookback: Number of bars on each side to compare.

    Returns:
        List of SwingPoint objects for swing highs.
    """
    highs = df["high"].values
    n = len(highs)
    window = 2 * lookback + 1
    if n < window:
        return []

    rolling_max = pd.Series(highs).rolling(window, center=True).max().values
    is_swing = np.zeros(n, dtype=bool)
    is_swing[lookback:n - lookback] = (
        highs[lookback:n - lookback] == rolling_max[lookback:n - lookback]
    )

    indices = np.where(is_swing)[0]
    timestamps = df.index
    return [
        SwingPoint(
            timestamp=timestamps[i],
            price=float(highs[i]),
            type="HIGH",
            index=int(i),
        )
        for i in indices
    ]


def find_swing_lows(df: pd.DataFrame, lookback: int = 5) -> list[SwingPoint]:
    """Find swing lows using rolling min comparison (vectorized).

    A swing low is a bar whose low is the min of the surrounding
    2*lookback+1 bars.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        lookback: Number of bars on each side to compare.

    Returns:
        List of SwingPoint objects for swing lows.
    """
    lows = df["low"].values
    n = len(lows)
    window = 2 * lookback + 1
    if n < window:
        return []

    rolling_min = pd.Series(lows).rolling(window, center=True).min().values
    is_swing = np.zeros(n, dtype=bool)
    is_swing[lookback:n - lookback] = (
        lows[lookback:n - lookback] == rolling_min[lookback:n - lookback]
    )

    indices = np.where(is_swing)[0]
    timestamps = df.index
    return [
        SwingPoint(
            timestamp=timestamps[i],
            price=float(lows[i]),
            type="LOW",
            index=int(i),
        )
        for i in indices
    ]


def detect_structure(
    df: pd.DataFrame,
    swing_highs: list[SwingPoint],
    swing_lows: list[SwingPoint],
) -> list[StructureEvent]:
    """Detect BOS and CHoCH events from swing points.

    BOS (Break of Structure): price closes beyond the most recent swing
    high (bullish) or swing low (bearish) — confirms trend continuation.

    CHoCH (Change of Character): in an uptrend, price breaks below the
    most recent swing low (bearish CHoCH signals reversal), vice versa.

    Args:
        df: OHLCV DataFrame.
        swing_highs: Sorted list of swing highs.
        swing_lows: Sorted list of swing lows.

    Returns:
        List of StructureEvent objects.
    """
    events: list[StructureEvent] = []
    closes = df["close"].values

    # Merge and sort all swings chronologically
    all_swings = sorted(swing_highs + swing_lows, key=lambda s: s.index)
    if len(all_swings) < 2:
        return events

    # Track current structure direction
    direction = "NEUTRAL"

    # Walk through bars checking for structural breaks
    sh_idx = 0
    sl_idx = 0
    active_sh: SwingPoint | None = None
    active_sl: SwingPoint | None = None

    for i in range(len(closes)):
        # Update active swing points as we pass them
        while sh_idx < len(swing_highs) and swing_highs[sh_idx].index <= i:
            active_sh = swing_highs[sh_idx]
            sh_idx += 1
        while sl_idx < len(swing_lows) and swing_lows[sl_idx].index <= i:
            active_sl = swing_lows[sl_idx]
            sl_idx += 1

        if active_sh is None or active_sl is None:
            continue

        # Bullish BOS: close above most recent swing high in an uptrend
        if closes[i] > active_sh.price and active_sh.index < i:
            if direction in ("BULLISH", "NEUTRAL"):
                events.append(StructureEvent(
                    timestamp=df.index[i],
                    price=float(closes[i]),
                    event_type="BOS",
                    direction="BULLISH",
                    index=i,
                ))
                direction = "BULLISH"
            else:
                # Was bearish, now breaking swing high = CHoCH
                events.append(StructureEvent(
                    timestamp=df.index[i],
                    price=float(closes[i]),
                    event_type="CHOCH",
                    direction="BULLISH",
                    index=i,
                ))
                direction = "BULLISH"
            # Update active_sh to prevent re-triggering
            active_sh = SwingPoint(df.index[i], closes[i], "HIGH", i)

        # Bearish BOS: close below most recent swing low in a downtrend
        if closes[i] < active_sl.price and active_sl.index < i:
            if direction in ("BEARISH", "NEUTRAL"):
                events.append(StructureEvent(
                    timestamp=df.index[i],
                    price=float(closes[i]),
                    event_type="BOS",
                    direction="BEARISH",
                    index=i,
                ))
                direction = "BEARISH"
            else:
                events.append(StructureEvent(
                    timestamp=df.index[i],
                    price=float(closes[i]),
                    event_type="CHOCH",
                    direction="BEARISH",
                    index=i,
                ))
                direction = "BEARISH"
            active_sl = SwingPoint(df.index[i], closes[i], "LOW", i)

    return events


def add_market_structure(
    df: pd.DataFrame,
    swing_lookback: int = 5,
) -> pd.DataFrame:
    """Add market structure columns to a DataFrame.

    Uses numpy arrays for column assignment to avoid slow df.iloc loops.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        swing_lookback: Number of bars on each side for pivot detection.

    Returns:
        DataFrame with added columns: swing_high, swing_low,
        structure_direction, last_bos_price, last_choch_price,
        structure_shift.
    """
    df = df.copy()
    n = len(df)

    swing_highs = find_swing_highs(df, swing_lookback)
    swing_lows = find_swing_lows(df, swing_lookback)
    events = detect_structure(df, swing_highs, swing_lows)

    # Build arrays — avoids slow df.iloc assignment in loop
    sh_arr = np.full(n, np.nan)
    sl_arr = np.full(n, np.nan)
    for sh in swing_highs:
        if 0 <= sh.index < n:
            sh_arr[sh.index] = sh.price
    for sl in swing_lows:
        if 0 <= sl.index < n:
            sl_arr[sl.index] = sl.price

    dir_arr = ["NEUTRAL"] * n
    bos_arr = np.full(n, np.nan)
    choch_arr = np.full(n, np.nan)
    shift_arr = np.zeros(n, dtype=bool)

    event_map: dict[int, StructureEvent] = {e.index: e for e in events}
    current_dir = "NEUTRAL"
    last_bos = np.nan
    last_choch = np.nan

    for i in range(n):
        if i in event_map:
            ev = event_map[i]
            current_dir = ev.direction
            if ev.event_type == "BOS":
                last_bos = ev.price
            elif ev.event_type == "CHOCH":
                last_choch = ev.price
                shift_arr[i] = True
        dir_arr[i] = current_dir
        bos_arr[i] = last_bos
        choch_arr[i] = last_choch

    df["swing_high"] = sh_arr
    df["swing_low"] = sl_arr
    df["structure_direction"] = dir_arr
    df["last_bos_price"] = bos_arr
    df["last_choch_price"] = choch_arr
    df["structure_shift"] = shift_arr

    return df
