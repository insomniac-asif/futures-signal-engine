"""Key level calculator — PDH/PDL/PDC, ONH/ONL, opening range, round numbers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass
class KeyLevels:
    """Key price levels for a trading session.

    Attributes:
        date: The trading date these levels apply to.
        instrument: Instrument symbol.
        pdh: Previous Day High.
        pdl: Previous Day Low.
        pdc: Previous Day Close.
        onh: Overnight High (ETH session before today's RTH).
        onl: Overnight Low (ETH session before today's RTH).
        or_high: Opening Range High (first N minutes of RTH).
        or_low: Opening Range Low (first N minutes of RTH).
        round_numbers: Nearby round number levels.
        fvg_zones: Active FVG zones as dicts with start, end, direction.
        ob_zones: Active order block zones as dicts with start, end, direction.
        liquidity_pools: Price levels where equal highs/lows cluster.
    """
    date: date
    instrument: str
    pdh: float
    pdl: float
    pdc: float
    onh: float | None = None
    onl: float | None = None
    or_high: float | None = None
    or_low: float | None = None
    round_numbers: list[float] | None = None
    fvg_zones: list[dict] | None = None
    ob_zones: list[dict] | None = None
    liquidity_pools: list[float] | None = None

    def to_dict(self) -> dict[str, float | None]:
        """Convert to a flat dict for use in signal scanning."""
        d = {
            "pdh": self.pdh,
            "pdl": self.pdl,
            "pdc": self.pdc,
            "onh": self.onh,
            "onl": self.onl,
            "or_high": self.or_high,
            "or_low": self.or_low,
        }
        return d

    def all_levels(self) -> list[tuple[str, float]]:
        """Return all non-None levels as (name, value) pairs."""
        levels = []
        for name in ("pdh", "pdl", "pdc", "onh", "onl", "or_high", "or_low"):
            val = getattr(self, name)
            if val is not None:
                levels.append((name, val))
        if self.round_numbers:
            for rn in self.round_numbers:
                levels.append(("round", rn))
        if self.fvg_zones:
            for z in self.fvg_zones:
                mid = (z["start"] + z["end"]) / 2
                label = f"fvg_{z['direction']}"
                levels.append((label, mid))
        if self.ob_zones:
            for z in self.ob_zones:
                mid = (z["start"] + z["end"]) / 2
                label = f"ob_{z['direction']}"
                levels.append((label, mid))
        if self.liquidity_pools:
            for p in self.liquidity_pools:
                levels.append(("liq_pool", p))
        return levels


def calculate_previous_day_levels(
    df: pd.DataFrame,
    target_date: date,
    rth_start: str = "09:30",
    rth_end: str = "16:00",
) -> tuple[float, float, float]:
    """Calculate PDH, PDL, PDC from the RTH session preceding target_date.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex spanning multiple days.
        target_date: The date to calculate levels for (uses previous trading day).
        rth_start: RTH start time.
        rth_end: RTH end time.

    Returns:
        Tuple of (pdh, pdl, pdc).

    Raises:
        ValueError: If no data found for the previous trading day.
    """
    # Get all dates in the data
    dates = sorted(df.index.date)
    unique_dates = sorted(set(dates))

    # Find the most recent weekday before target_date (skip weekends —
    # futures ETH starts Sunday evening but there's no RTH on weekends)
    prev_dates = [d for d in unique_dates if d < target_date and d.weekday() < 5]
    if not prev_dates:
        raise ValueError(f"No weekday trading data before {target_date}")

    prev_date = prev_dates[-1]

    # Filter to previous day's RTH session
    day_data = df[df.index.date == prev_date]
    rth_data = day_data.between_time(rth_start, rth_end)

    if rth_data.empty:
        raise ValueError(f"No RTH data for {prev_date}")

    pdh = float(rth_data["high"].max())
    pdl = float(rth_data["low"].min())
    pdc = float(rth_data["close"].iloc[-1])

    return pdh, pdl, pdc


def calculate_overnight_levels(
    df: pd.DataFrame,
    target_date: date,
    rth_end: str = "16:00",
    rth_start: str = "09:30",
) -> tuple[float | None, float | None]:
    """Calculate ONH and ONL from the ETH session before today's RTH open.

    Overnight = from previous day's RTH close to today's RTH open.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        target_date: The date to calculate overnight levels for.
        rth_end: Previous day's RTH end time.
        rth_start: Today's RTH start time.

    Returns:
        Tuple of (onh, onl), or (None, None) if no overnight data.
    """
    # Get previous trading day (skip weekends)
    unique_dates = sorted(set(df.index.date))
    prev_dates = [d for d in unique_dates if d < target_date and d.weekday() < 5]
    if not prev_dates:
        return None, None

    prev_date = prev_dates[-1]

    # Overnight = after prev RTH close until today's RTH open
    day_before = df[df.index.date == prev_date]
    after_close = day_before[day_before.index.time > pd.Timestamp(rth_end).time()]

    today = df[df.index.date == target_date]
    before_open = today[today.index.time < pd.Timestamp(rth_start).time()]

    overnight = pd.concat([after_close, before_open])

    if overnight.empty:
        return None, None

    onh = float(overnight["high"].max())
    onl = float(overnight["low"].min())

    return onh, onl


def calculate_opening_range(
    df: pd.DataFrame,
    target_date: date,
    rth_start: str = "09:30",
    or_minutes: int = 15,
) -> tuple[float | None, float | None]:
    """Calculate the Opening Range (OR) high and low.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        target_date: The date to calculate OR for.
        rth_start: RTH start time.
        or_minutes: Duration of the opening range in minutes.

    Returns:
        Tuple of (or_high, or_low), or (None, None) if insufficient data.
    """
    today = df[df.index.date == target_date]
    if today.empty:
        return None, None

    start_time = pd.Timestamp(rth_start).time()
    # Calculate OR end time
    start_dt = pd.Timestamp(f"{target_date} {rth_start}")
    end_dt = start_dt + pd.Timedelta(minutes=or_minutes)
    end_time = end_dt.time()

    or_data = today[
        (today.index.time >= start_time) & (today.index.time < end_time)
    ]

    if or_data.empty:
        return None, None

    or_high = float(or_data["high"].max())
    or_low = float(or_data["low"].min())

    return or_high, or_low


def calculate_round_numbers(
    price: float,
    instrument: str,
    n_levels: int = 3,
) -> list[float]:
    """Calculate nearby round number levels.

    Round numbers are psychologically significant support/resistance levels.
    The increment depends on the instrument's price scale.

    Args:
        price: Current price to find round numbers near.
        instrument: Instrument symbol (ES, NQ, GC).
        n_levels: Number of round numbers above and below to return.

    Returns:
        Sorted list of round number levels.
    """
    increments = {
        "ES": 50,      # 5800, 5850, 5900...
        "NQ": 500,     # 20000, 20500, 21000...
        "GC": 50,      # 3000, 3050, 3100...
    }
    increment = increments.get(instrument, 100)

    base = math.floor(price / increment) * increment
    levels = []
    for i in range(-n_levels, n_levels + 1):
        levels.append(base + i * increment)

    return sorted(levels)


def _extract_zones(prepared_df: pd.DataFrame) -> tuple[list[dict] | None, list[dict] | None, list[float] | None]:
    """Extract FVG zones, OB zones, and liquidity pools from a prepared DataFrame.

    Args:
        prepared_df: DataFrame with indicator columns already computed.

    Returns:
        Tuple of (fvg_zones, ob_zones, liquidity_pools).
    """
    if prepared_df.empty:
        return None, None, None

    last = prepared_df.iloc[-1]
    fvg_zones: list[dict] = []
    ob_zones: list[dict] = []
    liq_pools: list[float] = []

    # FVG zones from scalar columns
    for direction in ("bullish", "bearish"):
        start_col = f"fvg_{direction}_zone_start"
        end_col = f"fvg_{direction}_zone_end"
        if start_col in prepared_df.columns and end_col in prepared_df.columns:
            s = last.get(start_col, float("nan"))
            e = last.get(end_col, float("nan"))
            if not (isinstance(s, float) and math.isnan(s)) and not (isinstance(e, float) and math.isnan(e)):
                fvg_zones.append({"start": float(s), "end": float(e), "direction": direction})

    # OB zones from nearest distance columns
    for direction in ("bullish", "bearish"):
        in_col = f"ob_in_{direction}_zone"
        nearest_col = f"ob_nearest_{direction}"
        if nearest_col in prepared_df.columns:
            dist = last.get(nearest_col, float("nan"))
            if not (isinstance(dist, float) and math.isnan(dist)) and dist < float("inf"):
                price = last["close"]
                if direction == "bullish":
                    ob_price = price - dist
                else:
                    ob_price = price + dist
                ob_zones.append({"start": ob_price, "end": ob_price, "direction": direction})

    # Liquidity pools
    for col in ("liq_nearest_pool_above", "liq_nearest_pool_below"):
        if col in prepared_df.columns:
            dist = last.get(col, float("nan"))
            if not (isinstance(dist, float) and math.isnan(dist)) and dist < float("inf") and dist > 0:
                price = last["close"]
                if "above" in col:
                    liq_pools.append(price + dist)
                else:
                    liq_pools.append(price - dist)

    return fvg_zones or None, ob_zones or None, liq_pools or None


def calculate_key_levels(
    df: pd.DataFrame,
    target_date: date,
    instrument: str,
    rth_start: str = "09:30",
    rth_end: str = "16:00",
    or_minutes: int = 15,
    prepared_df: pd.DataFrame | None = None,
) -> KeyLevels:
    """Calculate all key levels for a given trading date.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex spanning multiple days.
        target_date: The date to calculate levels for.
        instrument: Instrument symbol (ES, NQ, GC).
        rth_start: RTH start time.
        rth_end: RTH end time.
        or_minutes: Opening range duration in minutes.
        prepared_df: Optional DataFrame with indicator columns for zone extraction.

    Returns:
        KeyLevels dataclass with all computed levels.
    """
    pdh, pdl, pdc = calculate_previous_day_levels(df, target_date, rth_start, rth_end)
    onh, onl = calculate_overnight_levels(df, target_date, rth_end, rth_start)
    or_high, or_low = calculate_opening_range(df, target_date, rth_start, or_minutes)
    round_numbers = calculate_round_numbers(pdc, instrument)

    fvg_zones = None
    ob_zones = None
    liq_pools = None
    if prepared_df is not None and not prepared_df.empty:
        fvg_zones, ob_zones, liq_pools = _extract_zones(prepared_df)

    return KeyLevels(
        date=target_date,
        instrument=instrument,
        pdh=pdh,
        pdl=pdl,
        pdc=pdc,
        onh=onh,
        onl=onl,
        or_high=or_high,
        or_low=or_low,
        round_numbers=round_numbers,
        fvg_zones=fvg_zones,
        ob_zones=ob_zones,
        liquidity_pools=liq_pools,
    )
