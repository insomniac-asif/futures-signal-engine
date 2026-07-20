"""Order Block Detector.

Identifies institutional order blocks:
- Bullish OB: last bearish candle before a strong bullish displacement (> 1.5 ATR)
- Bearish OB: last bullish candle before a strong bearish displacement
- OB zone = open-to-close of the OB candle (body, not wicks)
- Tracks mitigation (price returns to the OB zone AND closes inside) and expiration (200 bars).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd


@dataclass
class OrderBlock:
    """An order block zone."""
    high_price: float  # Top of OB body
    low_price: float   # Bottom of OB body
    direction: str     # "BULLISH" or "BEARISH"
    timestamp: datetime
    bar_index: int
    mitigated: bool = False
    mitigated_index: int | None = None

    @property
    def midpoint(self) -> float:
        """Midpoint of the OB zone."""
        return (self.high_price + self.low_price) / 2

    @property
    def size(self) -> float:
        """Size of the OB zone."""
        return self.high_price - self.low_price


def detect_order_blocks(
    df: pd.DataFrame,
    displacement_atr: float = 1.5,
    displacement_bars: int = 3,
    max_age: int = 200,
) -> list[OrderBlock]:
    """Detect order blocks in OHLCV data.

    Args:
        df: OHLCV DataFrame with 'atr' column.
        displacement_atr: Minimum displacement magnitude in ATR units.
        displacement_bars: Maximum bars for displacement to occur.
        max_age: OBs expire after this many bars if unmitigated.

    Returns:
        List of OrderBlock objects.
    """
    if "atr" not in df.columns:
        return []

    opens = df["open"].values
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr"].values
    blocks: list[OrderBlock] = []

    for i in range(1, len(df) - displacement_bars):
        atr_val = atrs[i]
        if np.isnan(atr_val) or atr_val <= 0:
            continue

        is_bearish_candle = closes[i] < opens[i]
        is_bullish_candle = closes[i] > opens[i]

        # Check for bullish displacement after this candle
        if is_bearish_candle:
            for j in range(1, displacement_bars + 1):
                if i + j >= len(df):
                    break
                move_up = highs[i + j] - closes[i]
                if move_up >= displacement_atr * atr_val:
                    ob_high = max(opens[i], closes[i])
                    ob_low = min(opens[i], closes[i])
                    blocks.append(OrderBlock(
                        high_price=float(ob_high),
                        low_price=float(ob_low),
                        direction="BULLISH",
                        timestamp=df.index[i],
                        bar_index=i,
                    ))
                    break

        # Check for bearish displacement after this candle
        if is_bullish_candle:
            for j in range(1, displacement_bars + 1):
                if i + j >= len(df):
                    break
                move_down = closes[i] - lows[i + j]
                if move_down >= displacement_atr * atr_val:
                    ob_high = max(opens[i], closes[i])
                    ob_low = min(opens[i], closes[i])
                    blocks.append(OrderBlock(
                        high_price=float(ob_high),
                        low_price=float(ob_low),
                        direction="BEARISH",
                        timestamp=df.index[i],
                        bar_index=i,
                    ))
                    break

    # Check mitigation and expiration
    for ob in blocks:
        if ob.mitigated:
            continue
        for j in range(ob.bar_index + 2, len(df)):
            if j - ob.bar_index > max_age:
                ob.mitigated = True
                ob.mitigated_index = j
                break

            # Mitigated when price trades back into the OB zone AND closes inside
            if ob.direction == "BULLISH":
                if lows[j] <= ob.high_price and closes[j] <= ob.high_price:
                    ob.mitigated = True
                    ob.mitigated_index = j
                    break
            else:
                if highs[j] >= ob.low_price and closes[j] >= ob.low_price:
                    ob.mitigated = True
                    ob.mitigated_index = j
                    break

    return blocks


def add_order_blocks(
    df: pd.DataFrame,
    displacement_atr: float = 1.5,
    max_age: int = 200,
) -> pd.DataFrame:
    """Add order block scalar columns to a DataFrame.

    Args:
        df: OHLCV DataFrame with 'atr' column required.
        displacement_atr: Minimum displacement in ATR units.
        max_age: OBs expire after this many bars.

    Returns:
        DataFrame with added scalar columns:
        ob_nearest_bullish, ob_nearest_bearish (distance),
        ob_in_bullish_zone, ob_in_bearish_zone (bool).
    """
    df = df.copy()
    blocks = detect_order_blocks(df, displacement_atr=displacement_atr, max_age=max_age)
    n = len(df)

    nearest_bull = np.full(n, np.nan)
    nearest_bear = np.full(n, np.nan)
    in_bull = np.zeros(n, dtype=bool)
    in_bear = np.zeros(n, dtype=bool)

    for i in range(n):
        close = df["close"].iloc[i]
        best_bull = np.inf
        best_bear = np.inf

        for ob in blocks:
            if ob.bar_index >= i:
                continue
            if ob.mitigated and ob.mitigated_index is not None and ob.mitigated_index <= i:
                continue
            if i - ob.bar_index > max_age:
                continue

            dist = abs(close - ob.midpoint)

            if ob.direction == "BULLISH":
                if dist < best_bull:
                    best_bull = dist
                    nearest_bull[i] = dist
                if ob.low_price <= close <= ob.high_price:
                    in_bull[i] = True
            else:
                if dist < best_bear:
                    best_bear = dist
                    nearest_bear[i] = dist
                if ob.low_price <= close <= ob.high_price:
                    in_bear[i] = True

    df["ob_nearest_bullish"] = nearest_bull
    df["ob_nearest_bearish"] = nearest_bear
    df["ob_in_bullish_zone"] = in_bull
    df["ob_in_bearish_zone"] = in_bear

    return df
