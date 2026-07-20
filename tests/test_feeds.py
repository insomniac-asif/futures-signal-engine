"""Tests for data feed loading and filtering."""

import os
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.data.feeds import load_csv, filter_rth, filter_eth, resample

ET = ZoneInfo("US/Eastern")


@pytest.fixture
def sample_csv(tmp_path):
    """Create a sample CSV file for testing."""
    csv_content = """datetime,open,high,low,close,volume
2026-03-13 09:30:00,5900.00,5905.00,5898.00,5903.00,5000
2026-03-13 09:35:00,5903.00,5908.00,5901.00,5906.00,4500
2026-03-13 09:40:00,5906.00,5910.00,5904.00,5909.00,4800
2026-03-13 09:45:00,5909.00,5912.00,5907.00,5911.00,5200
2026-03-13 09:50:00,5911.00,5915.00,5909.00,5913.00,4700
2026-03-13 09:55:00,5913.00,5916.00,5911.00,5914.00,4900
2026-03-13 10:00:00,5914.00,5918.00,5912.00,5916.00,5100
"""
    path = tmp_path / "test_es.csv"
    path.write_text(csv_content)
    return path


@pytest.fixture
def tradingview_csv(tmp_path):
    """Create a TradingView-style CSV."""
    csv_content = """time,open,high,low,close,Volume
2026-03-13T09:30:00-04:00,5900.00,5905.00,5898.00,5903.00,5000
2026-03-13T09:35:00-04:00,5903.00,5908.00,5901.00,5906.00,4500
"""
    path = tmp_path / "tv_export.csv"
    path.write_text(csv_content)
    return path


class TestLoadCSV:
    """Test CSV loading and normalization."""

    def test_load_basic_csv(self, sample_csv):
        df = load_csv(sample_csv)
        assert len(df) == 7
        assert list(df.columns[:5]) == ["open", "high", "low", "close", "volume"]

    def test_index_is_datetime(self, sample_csv):
        df = load_csv(sample_csv)
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.index.name == "timestamp"

    def test_timezone_aware(self, sample_csv):
        df = load_csv(sample_csv)
        assert df.index.tzinfo is not None

    def test_sorted_by_time(self, sample_csv):
        df = load_csv(sample_csv)
        assert df.index.is_monotonic_increasing

    def test_tradingview_format(self, tradingview_csv):
        df = load_csv(tradingview_csv)
        assert len(df) == 2
        assert "volume" in df.columns

    def test_missing_columns_raises(self, tmp_path):
        csv_content = "datetime,open,high\n2026-03-13 09:30:00,100,105\n"
        path = tmp_path / "bad.csv"
        path.write_text(csv_content)
        with pytest.raises(ValueError, match="Missing required columns"):
            load_csv(path)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_csv("/nonexistent/path.csv")


class TestFiltering:
    """Test RTH/ETH filtering."""

    def test_filter_rth(self, sample_csv):
        df = load_csv(sample_csv)
        rth = filter_rth(df)
        assert len(rth) == len(df)  # All sample data is RTH

    def test_filter_eth_empty_when_all_rth(self, sample_csv):
        df = load_csv(sample_csv)
        eth = filter_eth(df)
        assert len(eth) == 0

    def test_filter_rth_excludes_eth(self):
        """Bars outside RTH should be excluded."""
        idx = pd.DatetimeIndex(
            [
                datetime(2026, 3, 13, 8, 0, tzinfo=ET),   # Pre-market
                datetime(2026, 3, 13, 10, 0, tzinfo=ET),  # RTH
                datetime(2026, 3, 13, 17, 0, tzinfo=ET),  # After hours
            ],
            name="timestamp",
        )
        df = pd.DataFrame(
            {"open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1, 2, 3], "volume": [1, 2, 3]},
            index=idx,
        )
        rth = filter_rth(df)
        assert len(rth) == 1
        assert rth.index[0].hour == 10


class TestResample:
    """Test timeframe resampling."""

    def test_resample_5min_to_15min(self, sample_csv):
        df = load_csv(sample_csv)
        resampled = resample(df, "15min")
        assert len(resampled) < len(df)

    def test_resample_preserves_ohlcv(self, sample_csv):
        df = load_csv(sample_csv)
        resampled = resample(df, "15min")
        # High of resampled should be max of component bars
        assert resampled["high"].max() <= df["high"].max() + 1e-10
