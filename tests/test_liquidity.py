"""Tests for Liquidity Map indicator."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.indicators.liquidity import (
    find_liquidity_pools, detect_sweeps, add_liquidity_zones,
    LiquidityPool, LiquiditySweep,
)
from src.indicators.market_structure import find_swing_highs, find_swing_lows, SwingPoint

ET = ZoneInfo("US/Eastern")


def _make_equal_highs_data(n: int = 60) -> pd.DataFrame:
    """Create data with equal highs (liquidity pool above)."""
    timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
    rng = np.random.default_rng(42)
    prices = 5900 + np.sin(np.linspace(0, 4 * np.pi, n)) * 8 + rng.normal(0, 0.5, n)

    df = pd.DataFrame({
        "open": prices - 0.5, "high": prices + 2, "low": prices - 2,
        "close": prices + 0.5, "volume": 5000, "atr": 4.0,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
    return df


class TestLiquidityPools:
    """Test equal high/low clustering."""

    def test_finds_pools_from_equal_highs(self):
        sh1 = SwingPoint(datetime(2026, 3, 14, 10, 0, tzinfo=ET), 5910.0, "HIGH", 6)
        sh2 = SwingPoint(datetime(2026, 3, 14, 11, 0, tzinfo=ET), 5910.2, "HIGH", 18)
        pools = find_liquidity_pools([sh1, sh2], [], atr_val=4.0, tolerance_atr=0.1)
        above = [p for p in pools if p.direction == "ABOVE"]
        assert len(above) >= 1
        assert above[0].touch_count >= 2

    def test_finds_pools_from_equal_lows(self):
        sl1 = SwingPoint(datetime(2026, 3, 14, 10, 0, tzinfo=ET), 5890.0, "LOW", 6)
        sl2 = SwingPoint(datetime(2026, 3, 14, 11, 0, tzinfo=ET), 5890.1, "LOW", 18)
        pools = find_liquidity_pools([], [sl1, sl2], atr_val=4.0, tolerance_atr=0.1)
        below = [p for p in pools if p.direction == "BELOW"]
        assert len(below) >= 1

    def test_no_pools_with_spread_swings(self):
        sh1 = SwingPoint(datetime(2026, 3, 14, 10, 0, tzinfo=ET), 5910.0, "HIGH", 6)
        sh2 = SwingPoint(datetime(2026, 3, 14, 11, 0, tzinfo=ET), 5920.0, "HIGH", 18)
        pools = find_liquidity_pools([sh1, sh2], [], atr_val=4.0, tolerance_atr=0.1)
        assert len(pools) == 0


class TestSweepDetection:
    """Test liquidity sweep detection."""

    def test_detects_sweep_structure(self):
        n = 30
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        highs = np.full(n, 5905.0)
        lows = np.full(n, 5895.0)
        closes = np.full(n, 5900.0)
        volumes = np.full(n, 5000.0)

        # Swing high at bar 10
        highs[10] = 5910.0
        # Bar 12: sweep within 3 bars — pierces above 5910, closes below
        highs[12] = 5912.0
        closes[12] = 5908.0
        volumes[12] = 10000.0

        df = pd.DataFrame({
            "open": closes - 1, "high": highs, "low": lows,
            "close": closes, "volume": volumes,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))

        sh = [SwingPoint(timestamps[10], 5910.0, "HIGH", 10)]
        sweeps = detect_sweeps(df, sh, [], volume_spike=1.5)
        bearish = [s for s in sweeps if s.direction == "BEARISH"]
        assert len(bearish) >= 1

    def test_no_sweep_without_volume(self):
        n = 30
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        highs = np.full(n, 5905.0)
        lows = np.full(n, 5895.0)
        closes = np.full(n, 5900.0)
        volumes = np.full(n, 5000.0)

        highs[10] = 5910.0
        highs[12] = 5912.0
        closes[12] = 5908.0
        volumes[12] = 5000.0  # No spike

        df = pd.DataFrame({
            "open": closes - 1, "high": highs, "low": lows,
            "close": closes, "volume": volumes,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))

        sh = [SwingPoint(timestamps[10], 5910.0, "HIGH", 10)]
        sweeps = detect_sweeps(df, sh, [], volume_spike=1.5)
        assert len(sweeps) == 0

    def test_no_break_without_volume_checks_next_bar(self):
        """With M5 fix, a no-volume bar should NOT break the loop — next bar should be checked."""
        n = 30
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        highs = np.full(n, 5905.0)
        lows = np.full(n, 5895.0)
        closes = np.full(n, 5900.0)
        volumes = np.full(n, 5000.0)

        highs[10] = 5910.0
        # Bar 11: pierces but no volume
        highs[11] = 5912.0
        closes[11] = 5908.0
        volumes[11] = 5000.0  # No spike
        # Bar 12: pierces WITH volume
        highs[12] = 5913.0
        closes[12] = 5907.0
        volumes[12] = 10000.0  # Volume spike

        df = pd.DataFrame({
            "open": closes - 1, "high": highs, "low": lows,
            "close": closes, "volume": volumes,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))

        sh = [SwingPoint(timestamps[10], 5910.0, "HIGH", 10)]
        sweeps = detect_sweeps(df, sh, [], volume_spike=1.5)
        bearish = [s for s in sweeps if s.direction == "BEARISH"]
        assert len(bearish) >= 1


class TestAddLiquidityZones:
    """Test the add_liquidity_zones function."""

    def test_adds_scalar_columns(self):
        df = _make_equal_highs_data()
        result = add_liquidity_zones(df)
        assert "liq_nearest_pool_above" in result.columns
        assert "liq_nearest_pool_below" in result.columns
        assert "liq_pools_above_count" in result.columns
        assert "liq_pools_below_count" in result.columns
        assert "liq_sweep_detected" in result.columns
        assert "liq_sweep_direction" in result.columns
        assert "liq_sweep_level" in result.columns

    def test_no_object_columns(self):
        df = _make_equal_highs_data()
        result = add_liquidity_zones(df)
        assert "liq_pools_above" not in result.columns
        assert "liq_pools_below" not in result.columns

    def test_counts_are_integers(self):
        df = _make_equal_highs_data()
        result = add_liquidity_zones(df)
        assert result["liq_pools_above_count"].dtype in (int, np.int64, np.int32)

    def test_preserves_length(self):
        df = _make_equal_highs_data()
        result = add_liquidity_zones(df)
        assert len(result) == len(df)

    def test_short_data(self):
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(5)]
        df = pd.DataFrame({
            "open": 5900, "high": 5902, "low": 5898, "close": 5900,
            "volume": 5000, "atr": 4.0,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        result = add_liquidity_zones(df)
        assert len(result) == 5
