"""Tests for Consolidation Breakout setup detector."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.signals.models import Direction, SetupType
from src.signals.setups.consolidation_breakout import ConsolidationBreakoutSetup

ET = ZoneInfo("US/Eastern")


def _make_breakout_data(direction: str = "LONG") -> pd.DataFrame:
    """Create data with a consolidation breakout detected."""
    n = 20
    timestamps = [datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]

    df = pd.DataFrame({
        "open": 5900, "high": 5903, "low": 5897, "close": 5901,
        "volume": 5000, "atr": 4.0,
        "consolidation_breakout": False,
        "breakout_direction": "",
        "consolidation_high": np.nan,
        "consolidation_low": np.nan,
        "consolidation_bars": 0,
        "is_squeeze": False,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))

    # Set breakout at bar 10
    df.iloc[10, df.columns.get_loc("consolidation_breakout")] = True
    df.iloc[10, df.columns.get_loc("breakout_direction")] = direction
    df.iloc[10, df.columns.get_loc("consolidation_high")] = 5905.0
    df.iloc[10, df.columns.get_loc("consolidation_low")] = 5895.0
    df.iloc[10, df.columns.get_loc("consolidation_bars")] = 12

    if direction == "LONG":
        df.iloc[10, df.columns.get_loc("close")] = 5907.0
        df.iloc[10, df.columns.get_loc("high")] = 5908.0
    else:
        df.iloc[10, df.columns.get_loc("close")] = 5893.0
        df.iloc[10, df.columns.get_loc("low")] = 5892.0

    return df


class TestConsolidationBreakoutSetup:
    """Test consolidation breakout detection."""

    def test_long_breakout(self):
        df = _make_breakout_data("LONG")
        setup = ConsolidationBreakoutSetup()
        context = {"instrument": "ES", "rth_start": "09:30"}
        signals = setup.scan(df, {"pdh": 5920}, context)
        long_sigs = [s for s in signals if s.direction == Direction.LONG]
        assert len(long_sigs) >= 1
        assert long_sigs[0].setup_type == SetupType.CONSOLIDATION_BREAKOUT

    def test_short_breakout(self):
        df = _make_breakout_data("SHORT")
        setup = ConsolidationBreakoutSetup()
        context = {"instrument": "ES", "rth_start": "09:30"}
        signals = setup.scan(df, {"pdl": 5880}, context)
        short_sigs = [s for s in signals if s.direction == Direction.SHORT]
        assert len(short_sigs) >= 1

    def test_conservative_stop(self):
        df = _make_breakout_data("LONG")
        setup = ConsolidationBreakoutSetup(stop_mode="conservative")
        signals = setup.scan(df, {}, {"instrument": "ES", "rth_start": "09:30"})
        if signals:
            assert signals[0].stop_price == 5895.0  # consolidation_low

    def test_aggressive_stop(self):
        df = _make_breakout_data("LONG")
        setup = ConsolidationBreakoutSetup(stop_mode="aggressive")
        signals = setup.scan(df, {}, {"instrument": "ES", "rth_start": "09:30"})
        if signals:
            assert signals[0].stop_price == 5900.0  # midpoint

    def test_no_breakout_no_signal(self):
        n = 20
        timestamps = [datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        df = pd.DataFrame({
            "open": 5900, "high": 5903, "low": 5897, "close": 5901,
            "volume": 5000, "atr": 4.0,
            "consolidation_breakout": False, "breakout_direction": "",
            "consolidation_high": np.nan, "consolidation_low": np.nan,
            "consolidation_bars": 0, "is_squeeze": False,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        setup = ConsolidationBreakoutSetup()
        signals = setup.scan(df, {}, {"instrument": "ES"})
        assert len(signals) == 0

    def test_squeeze_boost_noted(self):
        df = _make_breakout_data("LONG")
        df.iloc[10, df.columns.get_loc("is_squeeze")] = True
        setup = ConsolidationBreakoutSetup()
        signals = setup.scan(df, {}, {"instrument": "ES", "rth_start": "09:30"})
        if signals:
            assert "squeeze" in signals[0].notes.lower()

    def test_score_has_mtf(self):
        df = _make_breakout_data("LONG")
        setup = ConsolidationBreakoutSetup()
        context = {"instrument": "ES", "rth_start": "09:30", "mtf_confluence": "STRONG"}
        signals = setup.scan(df, {}, context)
        for sig in signals:
            assert "mtf_confluence" in sig.score_breakdown

    def test_missing_columns(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "atr"])
        df.index.name = "timestamp"
        setup = ConsolidationBreakoutSetup()
        assert setup.scan(df, {}, {"instrument": "ES"}) == []

    def test_backtest_params(self):
        setup = ConsolidationBreakoutSetup(min_consol_bars=12, stop_mode="aggressive")
        params = setup.backtest_params()
        assert params["min_consol_bars"] == 12
        assert params["stop_mode"] == "aggressive"
