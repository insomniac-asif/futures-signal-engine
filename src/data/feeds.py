"""Data ingestion — load historical CSV/parquet data and normalize to standard OHLCV."""

from __future__ import annotations

import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")

REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}


def load_csv(
    path: str | Path,
    timezone: str = "US/Eastern",
    datetime_col: str | None = None,
) -> pd.DataFrame:
    """Load a CSV file and normalize to standard OHLCV DataFrame.

    Handles common CSV formats from TradingView exports, Databento,
    and generic OHLCV files. Column names are lowercased and mapped
    to the standard set: open, high, low, close, volume.

    Args:
        path: Path to the CSV file.
        timezone: Timezone to localize naive timestamps to.
        datetime_col: Name of the datetime column. Auto-detected if None.

    Returns:
        DataFrame with DatetimeIndex (tz-aware) and columns:
        open, high, low, close, volume.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If required columns are missing after normalization.
    """
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()

    # Map common column name variations
    col_map = {
        "date": "datetime",
        "time": "datetime",
        "timestamp": "datetime",
        "date/time": "datetime",
        "datetime": "datetime",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "v": "volume",
        "vol": "volume",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Identify datetime column
    dt_col = datetime_col or _find_datetime_col(df)
    if dt_col is None:
        raise ValueError(
            f"Cannot find datetime column in {path}. "
            f"Columns: {list(df.columns)}. "
            f"Provide datetime_col parameter."
        )

    try:
        df[dt_col] = pd.to_datetime(df[dt_col])
        # Mixed tz offsets (e.g. EST/EDT) may "succeed" but return object dtype
        if df[dt_col].dtype == "object":
            df[dt_col] = pd.to_datetime(df[dt_col], utc=True)
    except (ValueError, TypeError):
        # Mixed timezones (e.g. EST/EDT from yfinance) — parse via UTC first
        df[dt_col] = pd.to_datetime(df[dt_col], utc=True)

    tz = ZoneInfo(timezone)

    if df[dt_col].dt.tz is None:
        df[dt_col] = df[dt_col].dt.tz_localize(tz)
    else:
        df[dt_col] = df[dt_col].dt.tz_convert(tz)

    df = df.set_index(dt_col)
    df.index.name = "timestamp"

    # Validate required columns
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Keep only standard columns + any extras
    standard = ["open", "high", "low", "close", "volume"]
    extras = [c for c in df.columns if c not in standard]
    df = df[standard + extras]

    # Ensure numeric types
    for col in standard:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=standard)

    # Sanitize: drop bars with non-positive OHLC (e.g. the -5.0 sentinel in
    # 2010-2022 source data). Prices must be > 0; such rows corrupt ranges/stops.
    _ohlc = ["open", "high", "low", "close"]
    _bad = ~(df[_ohlc] > 0).all(axis=1)
    if _bad.any():
        logger.warning("Dropped %d bars with non-positive OHLC from %s", int(_bad.sum()), path)
        df = df[~_bad]

    df = df.sort_index()

    logger.info("Loaded %d bars from %s", len(df), path)
    return df


def load_parquet(
    path: str | Path,
    timezone: str = "US/Eastern",
) -> pd.DataFrame:
    """Load a Parquet file and normalize to standard OHLCV DataFrame.

    Args:
        path: Path to the Parquet file.
        timezone: Timezone to convert timestamps to.

    Returns:
        Normalized OHLCV DataFrame with tz-aware DatetimeIndex.
    """
    path = Path(path)
    df = pd.read_parquet(path)
    df.columns = df.columns.str.strip().str.lower()

    if not isinstance(df.index, pd.DatetimeIndex):
        dt_col = _find_datetime_col(df)
        if dt_col:
            df[dt_col] = pd.to_datetime(df[dt_col])
            df = df.set_index(dt_col)

    tz = ZoneInfo(timezone)
    if df.index.tz is None:
        df.index = df.index.tz_localize(tz)
    else:
        df.index = df.index.tz_convert(tz)

    df.index.name = "timestamp"

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.sort_index()
    return df


def filter_rth(
    df: pd.DataFrame,
    rth_start: str = "09:30",
    rth_end: str = "16:00",
) -> pd.DataFrame:
    """Filter DataFrame to Regular Trading Hours only.

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        rth_start: RTH start time (HH:MM format).
        rth_end: RTH end time (HH:MM format).

    Returns:
        DataFrame containing only bars within RTH.
    """
    return df.between_time(rth_start, rth_end)


def filter_eth(
    df: pd.DataFrame,
    rth_start: str = "09:30",
    rth_end: str = "16:00",
) -> pd.DataFrame:
    """Filter DataFrame to Extended Trading Hours only (outside RTH).

    Args:
        df: OHLCV DataFrame with tz-aware DatetimeIndex.
        rth_start: RTH start time (HH:MM format).
        rth_end: RTH end time (HH:MM format).

    Returns:
        DataFrame containing only bars outside RTH.
    """
    rth = df.between_time(rth_start, rth_end)
    return df.drop(rth.index)


def resample(
    df: pd.DataFrame,
    timeframe: str = "5min",
) -> pd.DataFrame:
    """Resample OHLCV data to a different timeframe.

    Args:
        df: Source OHLCV DataFrame.
        timeframe: Target timeframe (e.g., '5min', '15min', '1h').

    Returns:
        Resampled OHLCV DataFrame.
    """
    return df.resample(timeframe).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    ).dropna()


def _find_datetime_col(df: pd.DataFrame) -> str | None:
    """Auto-detect the datetime column in a DataFrame.

    Args:
        df: DataFrame to inspect.

    Returns:
        Column name if found, None otherwise.
    """
    if "datetime" in df.columns:
        return "datetime"

    for col in df.columns:
        if df[col].dtype == "object":
            try:
                pd.to_datetime(df[col].head(5))
                return col
            except (ValueError, TypeError):
                continue
    return None
