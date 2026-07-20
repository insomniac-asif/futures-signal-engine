"""Historical data loading and synthetic data generation for backtesting."""

from __future__ import annotations

from datetime import datetime, timedelta, date
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.data.feeds import load_csv, filter_rth

ET = ZoneInfo("US/Eastern")


def load_backtest_data(
    path: str | Path,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    rth_only: bool = True,
    timezone: str = "US/Eastern",
) -> pd.DataFrame:
    """Load and filter historical data for backtesting.

    Args:
        path: Path to CSV data file.
        start_date: Start date filter (inclusive).
        end_date: End date filter (inclusive).
        rth_only: If True, filter to RTH bars only.
        timezone: Timezone for timestamps.

    Returns:
        Filtered OHLCV DataFrame.
    """
    df = load_csv(path, timezone=timezone)

    if start_date:
        if isinstance(start_date, str):
            start_date = datetime.strptime(start_date, "%Y-%m-%d").date()
        df = df[df.index.date >= start_date]

    if end_date:
        if isinstance(end_date, str):
            end_date = datetime.strptime(end_date, "%Y-%m-%d").date()
        df = df[df.index.date <= end_date]

    if rth_only:
        df = filter_rth(df)

    return df


def generate_synthetic_data(
    instrument: str = "ES",
    start_date: str = "2025-09-01",
    end_date: str = "2026-03-01",
    timeframe_minutes: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic futures data for backtesting.

    Creates multi-day OHLCV data with realistic intraday patterns:
    - Higher volatility at open and close
    - Lower volatility during lunch
    - Occasional trend days and range days
    - Realistic volume patterns

    Args:
        instrument: Instrument symbol (ES, NQ, GC) for price range calibration.
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD).
        timeframe_minutes: Bar frequency in minutes.
        seed: Random seed for reproducibility.

    Returns:
        Multi-day OHLCV DataFrame with tz-aware DatetimeIndex.
    """
    rng = np.random.default_rng(seed)

    price_config = {
        "ES": {"base": 5900.0, "daily_vol": 20.0, "bar_vol": 2.0, "vol_base": 5000},
        "NQ": {"base": 20500.0, "daily_vol": 200.0, "bar_vol": 25.0, "vol_base": 3000},
        "GC": {"base": 3050.0, "daily_vol": 15.0, "bar_vol": 1.5, "vol_base": 2000},
    }
    cfg = price_config.get(instrument, price_config["ES"])

    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()

    all_bars = []
    current_price = cfg["base"]
    current_date = start

    while current_date <= end:
        # Skip weekends
        if current_date.weekday() >= 5:
            current_date += timedelta(days=1)
            continue

        # Daily bias: slight random drift
        daily_drift = rng.normal(0, cfg["daily_vol"] * 0.02)

        # Determine day type
        day_type = rng.choice(["trend_up", "trend_down", "range", "range"], p=[0.25, 0.25, 0.25, 0.25])

        # RTH session: 9:30 to 16:00 = 390 minutes
        bars_per_day = 390 // timeframe_minutes
        rth_start = datetime(
            current_date.year, current_date.month, current_date.day,
            9, 30, tzinfo=ET,
        )

        for i in range(bars_per_day):
            ts = rth_start + timedelta(minutes=timeframe_minutes * i)
            hour = ts.hour + ts.minute / 60.0

            # Intraday volatility pattern: higher at open/close, lower at lunch
            if hour < 10.5:
                vol_mult = 1.5  # Opening volatility
            elif hour < 13.0:
                vol_mult = 0.7  # Lunch doldrums
            elif hour < 15.0:
                vol_mult = 1.0  # Afternoon
            else:
                vol_mult = 1.3  # Close

            # Day type affects drift
            if day_type == "trend_up":
                bar_drift = cfg["bar_vol"] * 0.15
            elif day_type == "trend_down":
                bar_drift = -cfg["bar_vol"] * 0.15
            else:
                bar_drift = 0

            move = rng.normal(bar_drift + daily_drift / bars_per_day, cfg["bar_vol"] * vol_mult)
            new_price = current_price + move

            # Generate OHLC
            intra_noise = abs(rng.normal(0, cfg["bar_vol"] * 0.5))
            if move >= 0:
                open_p = current_price + rng.uniform(-0.5, 0.5) * cfg["bar_vol"] * 0.3
                close_p = new_price
                high_p = max(open_p, close_p) + intra_noise
                low_p = min(open_p, close_p) - intra_noise * 0.5
            else:
                open_p = current_price + rng.uniform(-0.5, 0.5) * cfg["bar_vol"] * 0.3
                close_p = new_price
                high_p = max(open_p, close_p) + intra_noise * 0.5
                low_p = min(open_p, close_p) - intra_noise

            # Volume pattern: higher at open/close
            vol = int(cfg["vol_base"] * vol_mult * rng.uniform(0.7, 1.3))

            all_bars.append({
                "timestamp": ts,
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": vol,
            })
            current_price = new_price

        current_date += timedelta(days=1)

    df = pd.DataFrame(all_bars).set_index("timestamp")
    df.index.name = "timestamp"
    return df
