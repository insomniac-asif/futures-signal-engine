"""MACD (Moving Average Convergence Divergence) — trend filter and divergence detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    source_col: str = "close",
    swing_lookback: int = 5,
) -> pd.DataFrame:
    """Add MACD indicator columns to DataFrame.

    Computes standard MACD (fast EMA minus slow EMA), signal line, histogram,
    trend direction, crossover events, and bullish/bearish price-MACD divergence.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        fast: Fast EMA period. Default 12.
        slow: Slow EMA period. Default 26.
        signal: Signal line EMA period. Default 9.
        source_col: Column to calculate MACD from. Default "close".
        swing_lookback: Bars on each side to confirm a swing high/low. Default 5.

    Returns:
        DataFrame with added columns:
            - macd_line: fast EMA - slow EMA
            - macd_signal: signal-period EMA of macd_line
            - macd_histogram: macd_line - macd_signal
            - macd_trend: "BULLISH" if macd_line > 0, "BEARISH" if < 0
            - macd_cross: "BULL_CROSS" / "BEAR_CROSS" / ""
            - macd_divergence: "BULLISH_DIV" / "BEARISH_DIV" / ""
    """
    df = df.copy()

    fast_ema = df[source_col].ewm(span=fast, adjust=False).mean()
    slow_ema = df[source_col].ewm(span=slow, adjust=False).mean()

    df["macd_line"] = fast_ema - slow_ema
    df["macd_signal"] = df["macd_line"].ewm(span=signal, adjust=False).mean()
    df["macd_histogram"] = df["macd_line"] - df["macd_signal"]

    df["macd_trend"] = np.where(df["macd_line"] > 0, "BULLISH", "BEARISH")

    # Crossover detection: compare current vs previous bar relationship
    prev_above = df["macd_line"].shift(1) > df["macd_signal"].shift(1)
    curr_above = df["macd_line"] > df["macd_signal"]
    bull_cross = (~prev_above) & curr_above
    bear_cross = prev_above & (~curr_above)
    df["macd_cross"] = np.where(bull_cross, "BULL_CROSS", np.where(bear_cross, "BEAR_CROSS", ""))

    # Divergence detection over last 50 bars
    df["macd_divergence"] = _detect_divergence(df, swing_lookback=swing_lookback)

    return df


def _detect_divergence(df: pd.DataFrame, swing_lookback: int = 5) -> pd.Series:
    """Detect bullish and bearish price-MACD divergence.

    Scans the most recent 50 bars for the last two swing lows (bullish div)
    and last two swing highs (bearish div).

    Returns:
        Series with "BULLISH_DIV", "BEARISH_DIV", or "" for each row.
    """
    n = len(df)
    result = [""] * n
    window = 2 * swing_lookback + 1

    if n < window + 1:
        return pd.Series(result, index=df.index)

    prices_low = df["low"].values
    prices_high = df["high"].values
    macd = df["macd_line"].values

    # Detect swing lows (local minima in price)
    swing_low_idx: list[int] = []
    swing_high_idx: list[int] = []

    for i in range(swing_lookback, n - swing_lookback):
        window_lows = prices_low[i - swing_lookback : i + swing_lookback + 1]
        if prices_low[i] == window_lows.min():
            swing_low_idx.append(i)

        window_highs = prices_high[i - swing_lookback : i + swing_lookback + 1]
        if prices_high[i] == window_highs.max():
            swing_high_idx.append(i)

    # For each bar, look back 50 bars and find last 2 swing lows/highs
    lookback_bars = 50
    for i in range(n):
        bar_min = max(0, i - lookback_bars)

        # Bullish divergence: last 2 swing lows in window
        recent_lows = [idx for idx in swing_low_idx if bar_min <= idx <= i]
        if len(recent_lows) >= 2:
            idx1 = recent_lows[-2]
            idx2 = recent_lows[-1]
            price_low1 = prices_low[idx1]
            price_low2 = prices_low[idx2]
            macd_low1 = macd[idx1]
            macd_low2 = macd[idx2]
            # Price makes lower low but MACD makes higher low
            if price_low2 < price_low1 and macd_low2 > macd_low1:
                result[i] = "BULLISH_DIV"
                continue

        # Bearish divergence: last 2 swing highs in window
        recent_highs = [idx for idx in swing_high_idx if bar_min <= idx <= i]
        if len(recent_highs) >= 2:
            idx1 = recent_highs[-2]
            idx2 = recent_highs[-1]
            price_high1 = prices_high[idx1]
            price_high2 = prices_high[idx2]
            macd_high1 = macd[idx1]
            macd_high2 = macd[idx2]
            # Price makes higher high but MACD makes lower high
            if price_high2 > price_high1 and macd_high2 < macd_high1:
                result[i] = "BEARISH_DIV"

    return pd.Series(result, index=df.index)
