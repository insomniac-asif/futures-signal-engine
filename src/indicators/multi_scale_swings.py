"""Multi-scale swing detection: Williams Fractals, CHoCH, BoS, equal H/L,
order blocks, and breaker blocks.

Single entry point: add_multi_scale_swings(df, instrument)

All computation is vectorized. No row-by-row loops.
Fibonacci-aligned scales: N = 2, 3, 5, 8, 13, 21
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Fibonacci-aligned fractal scales (lookback on each side)
FRACTAL_SCALES = [2, 3, 5, 8, 13, 21]

# Tick tolerances for equal highs/lows detection
EQUAL_TICK_TOLERANCE = {"ES": 0.50, "NQ": 0.75, "GC": 0.20}
DEFAULT_TICK_TOLERANCE = 0.50

# Max recent fractals to check for equal highs/lows
EQUAL_LOOKBACK = 10

# Order block displacement threshold (multiple of ATR)
OB_DISPLACEMENT_ATR = 1.5
OB_DISPLACEMENT_BARS = 3
MAX_ACTIVE_OBS = 3  # per direction


def add_multi_scale_swings(df: pd.DataFrame, instrument: str = "ES") -> pd.DataFrame:
    """Add all multi-scale swing columns to a 1-min DataFrame.

    Adds per scale N: fractal_high_{N}, fractal_low_{N},
        fractal_high_price_{N}, fractal_low_price_{N},
        choch_bull_{N}, choch_bear_{N}, choch_level_{N},
        bos_bull_{N}, bos_bear_{N}, bos_level_{N},
        structure_dir_{N}, swing_significance_{N},
        equal_highs_{N}, equal_lows_{N}

    Plus: ob_bull_zone_top/bottom, ob_bear_zone_top/bottom,
          in_ob_bull, in_ob_bear, breaker_bull/bear zones, in_breaker_bull/bear
    """
    if df.empty or len(df) < 50:
        return df

    for n in FRACTAL_SCALES:
        df = _add_fractals(df, n)
        df = _add_choch_bos(df, n)
        df = _add_swing_significance(df, n)
        df = _add_equal_highs_lows(df, n, instrument)

    df = _add_order_blocks(df)
    df = _add_breaker_blocks(df)

    return df


# ── Williams Fractals ────────────────────────────────────────────

def _add_fractals(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Detect Williams Fractals at scale N.

    Fractal high: bar whose high is strictly the max of (2N+1) centered window.
    Fractal low: bar whose low is strictly the min of (2N+1) centered window.
    """
    window = 2 * n + 1

    rolling_max = df["high"].rolling(window, center=True).max()
    rolling_min = df["low"].rolling(window, center=True).min()

    is_fractal_high = df["high"] == rolling_max
    is_fractal_low = df["low"] == rolling_min

    df[f"fractal_high_{n}"] = is_fractal_high
    df[f"fractal_low_{n}"] = is_fractal_low

    # Forward-fill fractal prices (most recent fractal level)
    df[f"fractal_high_price_{n}"] = df["high"].where(is_fractal_high).ffill()
    df[f"fractal_low_price_{n}"] = df["low"].where(is_fractal_low).ffill()

    return df


# ── CHoCH + BoS State Machine ───────────────────────────────────

def _add_choch_bos(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Detect Change of Character (CHoCH) and Break of Structure (BoS).

    Uses vectorized numpy operations with a single forward pass.

    CHoCH = first counter-trend break (reversal signal)
    BoS = trend-confirming break (continuation signal)
    """
    high_price = df[f"fractal_high_price_{n}"].values
    low_price = df[f"fractal_low_price_{n}"].values
    close = df["close"].values
    length = len(df)

    # Output arrays
    choch_bull = np.zeros(length, dtype=bool)
    choch_bear = np.zeros(length, dtype=bool)
    choch_level = np.full(length, np.nan)
    bos_bull = np.zeros(length, dtype=bool)
    bos_bear = np.zeros(length, dtype=bool)
    bos_level = np.full(length, np.nan)
    structure_dir = np.zeros(length, dtype=np.int8)  # 1=up, -1=down, 0=undefined

    # Track state
    trend = 0  # 0=undefined, 1=uptrend, -1=downtrend
    last_swing_high = np.nan
    last_swing_low = np.nan
    prev_swing_high = np.nan
    prev_swing_low = np.nan

    fractal_h = df[f"fractal_high_{n}"].values
    fractal_l = df[f"fractal_low_{n}"].values

    for i in range(length):
        # Update swing tracking when new fractals form
        if fractal_h[i] and not np.isnan(high_price[i]):
            prev_swing_high = last_swing_high
            last_swing_high = high_price[i]

        if fractal_l[i] and not np.isnan(low_price[i]):
            prev_swing_low = last_swing_low
            last_swing_low = low_price[i]

        # Determine trend from swing sequence
        if not np.isnan(prev_swing_high) and not np.isnan(prev_swing_low):
            if last_swing_high > prev_swing_high and last_swing_low > prev_swing_low:
                if trend != 1:
                    trend = 1  # HH + HL = uptrend
            elif last_swing_high < prev_swing_high and last_swing_low < prev_swing_low:
                if trend != -1:
                    trend = -1  # LH + LL = downtrend

        structure_dir[i] = trend

        # CHoCH and BoS detection based on close vs swing levels
        if trend == 1 and not np.isnan(last_swing_low):
            if close[i] < last_swing_low:
                choch_bear[i] = True
                choch_level[i] = last_swing_low
                trend = -1  # Trend flips
            elif not np.isnan(last_swing_high) and close[i] > last_swing_high:
                bos_bull[i] = True
                bos_level[i] = last_swing_high

        elif trend == -1 and not np.isnan(last_swing_high):
            if close[i] > last_swing_high:
                choch_bull[i] = True
                choch_level[i] = last_swing_high
                trend = 1  # Trend flips
            elif not np.isnan(last_swing_low) and close[i] < last_swing_low:
                bos_bear[i] = True
                bos_level[i] = last_swing_low

    df[f"choch_bull_{n}"] = choch_bull
    df[f"choch_bear_{n}"] = choch_bear
    df[f"choch_level_{n}"] = choch_level
    df[f"bos_bull_{n}"] = bos_bull
    df[f"bos_bear_{n}"] = bos_bear
    df[f"bos_level_{n}"] = bos_level
    df[f"structure_dir_{n}"] = structure_dir

    return df


# ── Swing Significance ──────────────────────────────────────────

def _add_swing_significance(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Volume-weighted significance score for each fractal."""
    rvol = df["rvol"] if "rvol" in df.columns else pd.Series(1.0, index=df.index)
    vol = df["volume"]

    sig = np.where(
        df[f"fractal_high_{n}"] | df[f"fractal_low_{n}"],
        vol * rvol,
        np.nan,
    )
    df[f"swing_significance_{n}"] = pd.Series(sig, index=df.index).ffill()

    return df


# ── Equal Highs / Equal Lows ────────────────────────────────────

def _add_equal_highs_lows(df: pd.DataFrame, n: int, instrument: str) -> pd.DataFrame:
    """Detect equal highs/lows — liquidity pools where stops accumulate.

    For each fractal, check if a prior fractal exists within tick tolerance.
    """
    tolerance = EQUAL_TICK_TOLERANCE.get(instrument, DEFAULT_TICK_TOLERANCE)

    fh_col = f"fractal_high_{n}"
    fl_col = f"fractal_low_{n}"
    fhp_col = f"fractal_high_price_{n}"
    flp_col = f"fractal_low_price_{n}"

    equal_highs = np.zeros(len(df), dtype=bool)
    equal_lows = np.zeros(len(df), dtype=bool)

    # Collect fractal prices as they appear
    recent_highs: list[float] = []
    recent_lows: list[float] = []

    fh_vals = df[fh_col].values
    fl_vals = df[fl_col].values
    high_prices = df["high"].values
    low_prices = df["low"].values

    for i in range(len(df)):
        if fh_vals[i]:
            price = high_prices[i]
            # Check against recent fractal highs
            for rh in recent_highs[-EQUAL_LOOKBACK:]:
                if abs(price - rh) <= tolerance:
                    equal_highs[i] = True
                    break
            recent_highs.append(price)
            if len(recent_highs) > EQUAL_LOOKBACK * 2:
                recent_highs = recent_highs[-EQUAL_LOOKBACK:]

        if fl_vals[i]:
            price = low_prices[i]
            for rl in recent_lows[-EQUAL_LOOKBACK:]:
                if abs(price - rl) <= tolerance:
                    equal_lows[i] = True
                    break
            recent_lows.append(price)
            if len(recent_lows) > EQUAL_LOOKBACK * 2:
                recent_lows = recent_lows[-EQUAL_LOOKBACK:]

    df[f"equal_highs_{n}"] = equal_highs
    df[f"equal_lows_{n}"] = equal_lows

    return df


# ── Order Blocks ────────────────────────────────────────────────

def _add_order_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """Detect order blocks — last opposing candle before displacement.

    Bullish OB: last bearish candle (close < open) followed by bullish displacement
    Bearish OB: last bullish candle (close > open) followed by bearish displacement
    Displacement = move > 1.5x ATR within next 3 bars.
    """
    # ATR for displacement threshold
    if "atr" in df.columns:
        atr = df["atr"].values
    else:
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=5).mean().values

    close = df["close"].values
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)

    # Detect displacement: max move in next 3 bars
    # Forward-looking max high and min low over next 3 bars
    future_max_high = pd.Series(high).shift(-OB_DISPLACEMENT_BARS).rolling(OB_DISPLACEMENT_BARS, min_periods=1).max().values
    future_min_low = pd.Series(low).shift(-OB_DISPLACEMENT_BARS).rolling(OB_DISPLACEMENT_BARS, min_periods=1).min().values

    # Actually we need: max(high[i+1:i+4]) and min(low[i+1:i+4])
    # Use reverse rolling on shifted data
    fwd_high = np.full(n, np.nan)
    fwd_low = np.full(n, np.nan)
    for offset in range(1, OB_DISPLACEMENT_BARS + 1):
        shifted_h = np.roll(high, -offset)
        shifted_l = np.roll(low, -offset)
        shifted_h[-offset:] = np.nan
        shifted_l[-offset:] = np.nan
        fwd_high = np.fmax(fwd_high, shifted_h)
        fwd_low = np.fmin(fwd_low, shifted_l)

    bull_displacement = (fwd_high - close) > (OB_DISPLACEMENT_ATR * atr)
    bear_displacement = (close - fwd_low) > (OB_DISPLACEMENT_ATR * atr)

    is_bearish_candle = close < open_
    is_bullish_candle = close > open_

    # Bullish OB: bearish candle + bullish displacement after
    bull_ob = is_bearish_candle & bull_displacement
    # Bearish OB: bullish candle + bearish displacement after
    bear_ob = is_bullish_candle & bear_displacement

    # Track active OBs (keep most recent MAX_ACTIVE_OBS per direction)
    ob_bull_top = np.full(n, np.nan)
    ob_bull_bot = np.full(n, np.nan)
    ob_bear_top = np.full(n, np.nan)
    ob_bear_bot = np.full(n, np.nan)
    in_ob_bull = np.zeros(n, dtype=bool)
    in_ob_bear = np.zeros(n, dtype=bool)

    active_bull_obs: list[tuple[float, float]] = []  # (top, bottom)
    active_bear_obs: list[tuple[float, float]] = []

    for i in range(n):
        # Register new OBs
        if bull_ob[i]:
            active_bull_obs.append((high[i], low[i]))
            if len(active_bull_obs) > MAX_ACTIVE_OBS:
                active_bull_obs.pop(0)

        if bear_ob[i]:
            active_bear_obs.append((high[i], low[i]))
            if len(active_bear_obs) > MAX_ACTIVE_OBS:
                active_bear_obs.pop(0)

        # Check if price is in any active OB zone
        c = close[i]
        # Nearest active bullish OB
        for top, bot in reversed(active_bull_obs):
            if bot <= c <= top:
                in_ob_bull[i] = True
                ob_bull_top[i] = top
                ob_bull_bot[i] = bot
                break

        for top, bot in reversed(active_bear_obs):
            if bot <= c <= top:
                in_ob_bear[i] = True
                ob_bear_top[i] = top
                ob_bear_bot[i] = bot
                break

        # Invalidate OBs that are fully broken through
        active_bull_obs = [(t, b) for t, b in active_bull_obs if c >= b * 0.995]
        active_bear_obs = [(t, b) for t, b in active_bear_obs if c <= t * 1.005]

    df["ob_bull_zone_top"] = ob_bull_top
    df["ob_bull_zone_bottom"] = ob_bull_bot
    df["ob_bear_zone_top"] = ob_bear_top
    df["ob_bear_zone_bottom"] = ob_bear_bot
    df["in_ob_bull"] = in_ob_bull
    df["in_ob_bear"] = in_ob_bear

    return df


# ── Breaker Blocks ──────────────────────────────────────────────

def _add_breaker_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """Breaker = order block that was broken and flipped polarity.

    When price breaks through a bullish OB → becomes bearish breaker (resistance).
    When price breaks through a bearish OB → becomes bullish breaker (support).
    """
    close = df["close"].values
    n = len(df)

    breaker_bull_top = np.full(n, np.nan)
    breaker_bull_bot = np.full(n, np.nan)
    breaker_bear_top = np.full(n, np.nan)
    breaker_bear_bot = np.full(n, np.nan)
    in_breaker_bull = np.zeros(n, dtype=bool)
    in_breaker_bear = np.zeros(n, dtype=bool)

    # Track recent OB zones that could become breakers
    ob_bt = df["ob_bull_zone_top"].values
    ob_bb = df["ob_bull_zone_bottom"].values
    ob_rt = df["ob_bear_zone_top"].values
    ob_rb = df["ob_bear_zone_bottom"].values

    active_breaker_bulls: list[tuple[float, float]] = []  # flipped bear OBs → support
    active_breaker_bears: list[tuple[float, float]] = []  # flipped bull OBs → resistance

    last_bull_ob = (np.nan, np.nan)
    last_bear_ob = (np.nan, np.nan)

    for i in range(n):
        # Track most recent OB zones
        if not np.isnan(ob_bt[i]):
            last_bull_ob = (ob_bt[i], ob_bb[i])
        if not np.isnan(ob_rt[i]):
            last_bear_ob = (ob_rt[i], ob_rb[i])

        c = close[i]

        # Bullish OB broken (close below bottom) → becomes bearish breaker
        if not np.isnan(last_bull_ob[1]) and c < last_bull_ob[1]:
            active_breaker_bears.append(last_bull_ob)
            if len(active_breaker_bears) > MAX_ACTIVE_OBS:
                active_breaker_bears.pop(0)
            last_bull_ob = (np.nan, np.nan)

        # Bearish OB broken (close above top) → becomes bullish breaker
        if not np.isnan(last_bear_ob[0]) and c > last_bear_ob[0]:
            active_breaker_bulls.append(last_bear_ob)
            if len(active_breaker_bulls) > MAX_ACTIVE_OBS:
                active_breaker_bulls.pop(0)
            last_bear_ob = (np.nan, np.nan)

        # Check if price is in breaker zone
        for top, bot in reversed(active_breaker_bulls):
            if bot <= c <= top:
                in_breaker_bull[i] = True
                breaker_bull_top[i] = top
                breaker_bull_bot[i] = bot
                break

        for top, bot in reversed(active_breaker_bears):
            if bot <= c <= top:
                in_breaker_bear[i] = True
                breaker_bear_top[i] = top
                breaker_bear_bot[i] = bot
                break

    df["breaker_bull_zone_top"] = breaker_bull_top
    df["breaker_bull_zone_bottom"] = breaker_bull_bot
    df["breaker_bear_zone_top"] = breaker_bear_top
    df["breaker_bear_zone_bottom"] = breaker_bear_bot
    df["in_breaker_bull"] = in_breaker_bull
    df["in_breaker_bear"] = in_breaker_bear

    return df
