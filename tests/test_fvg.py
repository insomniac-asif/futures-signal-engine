"""Tests for Fair Value Gap indicator."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.indicators.fvg import detect_fvgs, add_fvg, FVGZone

ET = ZoneInfo("US/Eastern")


def _make_fvg_data(gap_type: str = "bullish", n: int = 20) -> pd.DataFrame:
    """Create data with a clear FVG."""
    timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
    opens = np.full(n, 5900.0)
    highs = np.full(n, 5902.0)
    lows = np.full(n, 5898.0)
    closes = np.full(n, 5901.0)

    if gap_type == "bullish":
        # candle 5 high < candle 7 low → bullish FVG at candle 7
        highs[5] = 5902.0
        lows[7] = 5905.0
        highs[7] = 5908.0
        closes[7] = 5907.0
        opens[7] = 5905.5
    elif gap_type == "bearish":
        # candle 5 low > candle 7 high → bearish FVG
        lows[5] = 5900.0
        highs[7] = 5897.0
        lows[7] = 5894.0
        closes[7] = 5895.0
        opens[7] = 5896.5

    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": 5000,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))


class TestDetectFVGs:
    """Test FVG detection logic."""

    def test_detects_bullish_fvg(self):
        df = _make_fvg_data("bullish")
        zones = detect_fvgs(df)
        bullish = [z for z in zones if z.direction == "BULLISH"]
        assert len(bullish) >= 1
        assert bullish[0].start_price < bullish[0].end_price

    def test_detects_bearish_fvg(self):
        df = _make_fvg_data("bearish")
        zones = detect_fvgs(df)
        bearish = [z for z in zones if z.direction == "BEARISH"]
        assert len(bearish) >= 1

    def test_fvg_zone_properties(self):
        df = _make_fvg_data("bullish")
        zones = detect_fvgs(df)
        if zones:
            z = zones[0]
            assert z.size > 0
            assert z.start_price < z.midpoint < z.end_price or z.start_price > z.midpoint > z.end_price

    def test_no_fvg_in_flat_data(self):
        n = 20
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        df = pd.DataFrame({
            "open": 5900, "high": 5901, "low": 5899, "close": 5900, "volume": 5000,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        zones = detect_fvgs(df)
        assert len(zones) == 0

    def test_fill_detection(self):
        df = _make_fvg_data("bullish")
        # Modify later bars to fill the FVG by trading back down into the gap
        df.iloc[10:, df.columns.get_loc("low")] = 5903.0  # Enters the gap from above
        zones = detect_fvgs(df)
        bullish = [z for z in zones if z.direction == "BULLISH"]
        if bullish:
            filled = [z for z in bullish if z.filled]
            assert len(filled) >= 1

    def test_expiration_sets_expired(self):
        zones = detect_fvgs(_make_fvg_data("bullish"), max_age=5)
        for z in zones:
            # Should be expired or filled with such short max_age
            assert z.filled or z.expired

    def test_short_data(self):
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET)]
        df = pd.DataFrame({
            "open": [5900], "high": [5902], "low": [5898], "close": [5901], "volume": [5000],
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        zones = detect_fvgs(df)
        assert zones == []

    def test_bar_index_is_third_candle(self):
        """FVG bar_index should be the 3rd candle (completion bar)."""
        df = _make_fvg_data("bullish")
        zones = detect_fvgs(df)
        bullish = [z for z in zones if z.direction == "BULLISH"]
        if bullish:
            # The FVG comparing bars 5 and 7 should have bar_index=7
            assert bullish[0].bar_index == 7


class TestAddFVG:
    """Test the add_fvg column function."""

    def test_adds_all_scalar_columns(self):
        df = _make_fvg_data("bullish")
        result = add_fvg(df)
        assert "fvg_nearest_bullish" in result.columns
        assert "fvg_nearest_bearish" in result.columns
        assert "fvg_in_bullish_zone" in result.columns
        assert "fvg_in_bearish_zone" in result.columns
        assert "fvg_bullish_zone_start" in result.columns
        assert "fvg_bullish_zone_end" in result.columns
        assert "fvg_bearish_zone_start" in result.columns
        assert "fvg_bearish_zone_end" in result.columns

    def test_no_object_columns(self):
        df = _make_fvg_data("bullish")
        result = add_fvg(df)
        assert "fvg_bullish_zones" not in result.columns
        assert "fvg_bearish_zones" not in result.columns

    def test_in_zone_bool(self):
        df = _make_fvg_data("bullish")
        result = add_fvg(df)
        assert result["fvg_in_bullish_zone"].dtype == bool

    def test_preserves_ohlcv(self):
        df = _make_fvg_data("bullish")
        result = add_fvg(df)
        assert len(result) == len(df)
        assert "open" in result.columns
