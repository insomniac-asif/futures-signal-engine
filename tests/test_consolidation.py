"""Tests for Consolidation Detector indicator."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.indicators.consolidation import add_consolidation
from src.indicators.atr import add_atr

ET = ZoneInfo("US/Eastern")


def _make_consolidation_data(n: int = 60) -> pd.DataFrame:
    """Create data with a consolidation period followed by breakout."""
    timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
    prices = np.full(n, 5900.0)
    volumes = np.full(n, 5000)

    # First 15 bars: normal volatility
    for i in range(15):
        prices[i] = 5900 + np.random.default_rng(42 + i).normal(0, 3)
        volumes[i] = 6000

    # Bars 15-40: tight consolidation with low volume
    for i in range(15, 40):
        prices[i] = 5900 + np.random.default_rng(42 + i).normal(0, 0.5)
        volumes[i] = 2000  # Low volume

    # Bars 40+: breakout with high volume
    for i in range(40, n):
        prices[i] = 5905 + (i - 40) * 0.5
        volumes[i] = 8000

    df = pd.DataFrame({
        "open": prices - 0.3, "high": prices + 1, "low": prices - 1,
        "close": prices + 0.3, "volume": volumes,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
    df = add_atr(df)
    return df


class TestConsolidationDetection:
    """Test consolidation detection."""

    def test_adds_all_columns(self):
        df = _make_consolidation_data()
        result = add_consolidation(df)
        assert "is_consolidating" in result.columns
        assert "consolidation_high" in result.columns
        assert "consolidation_low" in result.columns
        assert "consolidation_bars" in result.columns
        assert "is_squeeze" in result.columns
        assert "consolidation_breakout" in result.columns
        assert "breakout_direction" in result.columns

    def test_detects_consolidation(self):
        df = _make_consolidation_data()
        result = add_consolidation(df, min_bars=8, max_range_atr=2.0, volume_contraction=0.9)
        assert result["is_consolidating"].any()

    def test_consolidation_range(self):
        df = _make_consolidation_data()
        result = add_consolidation(df, min_bars=8, max_range_atr=2.0, volume_contraction=0.9)
        consol = result[result["is_consolidating"]]
        if len(consol) > 0:
            for _, row in consol.iterrows():
                assert row["consolidation_high"] >= row["consolidation_low"]

    def test_no_atr_returns_defaults(self):
        n = 30
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        df = pd.DataFrame({
            "open": 5900, "high": 5901, "low": 5899, "close": 5900, "volume": 5000,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        result = add_consolidation(df)
        assert not result["is_consolidating"].any()

    def test_short_data(self):
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(3)]
        df = pd.DataFrame({
            "open": 5900, "high": 5901, "low": 5899, "close": 5900, "volume": 5000, "atr": 3.0,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        result = add_consolidation(df, min_bars=8)
        assert not result["is_consolidating"].any()

    def test_preserves_length(self):
        df = _make_consolidation_data()
        result = add_consolidation(df)
        assert len(result) == len(df)

    def test_squeeze_detection(self):
        df = _make_consolidation_data()
        result = add_consolidation(df)
        # Squeeze column exists and has boolean values
        assert result["is_squeeze"].dtype == bool

    def test_breakout_direction_values(self):
        df = _make_consolidation_data()
        result = add_consolidation(df)
        valid = {"", "LONG", "SHORT"}
        assert set(result["breakout_direction"].unique()).issubset(valid)
