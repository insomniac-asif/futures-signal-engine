"""Shared test fixtures for the signal engine test suite."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.config import load_settings


ET = ZoneInfo("US/Eastern")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def settings():
    """Load real settings from config files."""
    return load_settings(PROJECT_ROOT / "config")


@pytest.fixture
def es_instrument(settings):
    """ES instrument config."""
    return settings.get_instrument("ES")


@pytest.fixture
def nq_instrument(settings):
    """NQ instrument config."""
    return settings.get_instrument("NQ")


@pytest.fixture
def gc_instrument(settings):
    """GC instrument config."""
    return settings.get_instrument("GC")


def make_ohlcv(
    n_bars: int = 100,
    start_price: float = 5900.0,
    volatility: float = 2.0,
    start_time: datetime | None = None,
    freq_minutes: int = 5,
    trend: float = 0.0,
    volume_mean: int = 5000,
) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing.

    Args:
        n_bars: Number of bars to generate.
        start_price: Starting close price.
        volatility: Standard deviation of per-bar moves in points.
        start_time: Starting timestamp (defaults to 9:30 ET today).
        freq_minutes: Bar frequency in minutes.
        trend: Drift per bar in points (positive = uptrend).
        volume_mean: Mean volume per bar.

    Returns:
        DataFrame with columns: open, high, low, close, volume
        and a timezone-aware DatetimeIndex.
    """
    if start_time is None:
        today = datetime.now(ET).replace(hour=9, minute=30, second=0, microsecond=0)
        start_time = today

    rng = np.random.default_rng(42)
    timestamps = [start_time + timedelta(minutes=freq_minutes * i) for i in range(n_bars)]

    closes = [start_price]
    for _ in range(n_bars - 1):
        move = rng.normal(trend, volatility)
        closes.append(closes[-1] + move)
    closes = np.array(closes)

    # Build OHLC from closes
    noise = rng.uniform(0.5, 2.0, size=n_bars)
    highs = closes + noise
    lows = closes - noise
    opens = np.roll(closes, 1)
    opens[0] = start_price

    # Ensure OHLC validity
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    volumes = rng.poisson(volume_mean, size=n_bars)

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=pd.DatetimeIndex(timestamps, name="timestamp"),
    )
    return df


@pytest.fixture
def es_5min_data() -> pd.DataFrame:
    """Synthetic ES 5-min data for a full RTH session (78 bars)."""
    start = datetime(2026, 3, 13, 9, 30, tzinfo=ET)
    return make_ohlcv(
        n_bars=78,
        start_price=5900.0,
        volatility=2.0,
        start_time=start,
        freq_minutes=5,
        volume_mean=5000,
    )


@pytest.fixture
def nq_5min_data() -> pd.DataFrame:
    """Synthetic NQ 5-min data for a full RTH session."""
    start = datetime(2026, 3, 13, 9, 30, tzinfo=ET)
    return make_ohlcv(
        n_bars=78,
        start_price=20500.0,
        volatility=30.0,
        start_time=start,
        freq_minutes=5,
        volume_mean=3000,
    )


@pytest.fixture
def gc_5min_data() -> pd.DataFrame:
    """Synthetic GC 5-min data for a full RTH session (48 bars, closes 13:30)."""
    start = datetime(2026, 3, 13, 9, 30, tzinfo=ET)
    return make_ohlcv(
        n_bars=48,
        start_price=3050.0,
        volatility=1.5,
        start_time=start,
        freq_minutes=5,
        volume_mean=2000,
    )


@pytest.fixture
def sample_levels() -> dict[str, float]:
    """Sample key levels for testing."""
    return {
        "pdh": 5920.0,
        "pdl": 5870.0,
        "pdc": 5895.0,
        "onh": 5910.0,
        "onl": 5880.0,
    }
