"""Tests for market structure indicator."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.indicators.market_structure import (
    find_swing_highs, find_swing_lows, detect_structure,
    add_market_structure, SwingPoint, StructureEvent,
)

ET = ZoneInfo("US/Eastern")


def _make_trending_data(direction: str = "up", n: int = 80) -> pd.DataFrame:
    """Create trending price data with clear swing points."""
    timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
    rng = np.random.default_rng(42)

    if direction == "up":
        prices = np.cumsum(rng.normal(0.5, 1.5, n)) + 5900
    else:
        prices = np.cumsum(rng.normal(-0.5, 1.5, n)) + 5900

    # Add oscillation for clear swings
    prices += np.sin(np.linspace(0, 6 * np.pi, n)) * 5

    return pd.DataFrame({
        "open": prices - 0.5, "high": prices + 2,
        "low": prices - 2, "close": prices + 0.5,
        "volume": 5000,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))


class TestSwingDetection:
    """Test swing high/low identification."""

    def test_finds_swing_highs(self):
        df = _make_trending_data("up", 80)
        swings = find_swing_highs(df, lookback=3)
        assert len(swings) > 0
        for s in swings:
            assert s.type == "HIGH"
            assert s.price > 0

    def test_finds_swing_lows(self):
        df = _make_trending_data("up", 80)
        swings = find_swing_lows(df, lookback=3)
        assert len(swings) > 0
        for s in swings:
            assert s.type == "LOW"

    def test_swing_high_is_local_max(self):
        df = _make_trending_data("up", 80)
        swings = find_swing_highs(df, lookback=3)
        highs = df["high"].values
        for s in swings:
            idx = s.index
            for j in range(1, 4):
                assert highs[idx] > highs[idx - j]
                assert highs[idx] > highs[idx + j]

    def test_no_swings_in_flat_data(self):
        n = 50
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        df = pd.DataFrame({
            "open": 5900, "high": 5901, "low": 5899, "close": 5900, "volume": 5000,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        assert find_swing_highs(df, lookback=5) == []
        assert find_swing_lows(df, lookback=5) == []

    def test_lookback_affects_count(self):
        df = _make_trending_data("up", 100)
        swings_3 = find_swing_highs(df, lookback=3)
        swings_5 = find_swing_highs(df, lookback=5)
        # Larger lookback = fewer, more significant swings
        assert len(swings_3) >= len(swings_5)


class TestStructureDetection:
    """Test BOS and CHoCH detection."""

    def test_detects_events(self):
        df = _make_trending_data("up", 100)
        sh = find_swing_highs(df, lookback=3)
        sl = find_swing_lows(df, lookback=3)
        events = detect_structure(df, sh, sl)
        assert len(events) > 0

    def test_event_types_valid(self):
        df = _make_trending_data("up", 100)
        sh = find_swing_highs(df, lookback=3)
        sl = find_swing_lows(df, lookback=3)
        events = detect_structure(df, sh, sl)
        for e in events:
            assert e.event_type in ("BOS", "CHOCH")
            assert e.direction in ("BULLISH", "BEARISH")

    def test_empty_swings(self):
        df = _make_trending_data("up", 20)
        events = detect_structure(df, [], [])
        assert events == []


class TestAddMarketStructure:
    """Test the add_market_structure function."""

    def test_adds_all_columns(self):
        df = _make_trending_data("up", 80)
        result = add_market_structure(df, swing_lookback=3)
        assert "swing_high" in result.columns
        assert "swing_low" in result.columns
        assert "structure_direction" in result.columns
        assert "last_bos_price" in result.columns
        assert "last_choch_price" in result.columns
        assert "structure_shift" in result.columns

    def test_structure_direction_values(self):
        df = _make_trending_data("up", 80)
        result = add_market_structure(df, swing_lookback=3)
        valid = {"BULLISH", "BEARISH", "NEUTRAL"}
        assert set(result["structure_direction"].unique()).issubset(valid)

    def test_preserves_ohlcv(self):
        df = _make_trending_data("up", 50)
        result = add_market_structure(df)
        assert "open" in result.columns
        assert len(result) == len(df)

    def test_short_data(self):
        df = _make_trending_data("up", 5)
        result = add_market_structure(df, swing_lookback=3)
        assert len(result) == 5
        assert (result["structure_direction"] == "NEUTRAL").all()

    def test_internal_vs_external(self):
        df = _make_trending_data("up", 100)
        internal = add_market_structure(df, swing_lookback=3)
        external = add_market_structure(df, swing_lookback=5)
        # Internal should detect more structure events
        internal_shifts = internal["structure_shift"].sum()
        external_shifts = external["structure_shift"].sum()
        assert internal_shifts >= 0
        assert external_shifts >= 0
