"""Tests for Liquidity Sweep Reversal setup detector."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.signals.models import Direction, SetupType
from src.signals.setups.liquidity_sweep import LiquiditySweepSetup

ET = ZoneInfo("US/Eastern")


def _make_sweep_data(direction: str = "BULLISH") -> pd.DataFrame:
    """Create data with a liquidity sweep detected."""
    n = 20
    timestamps = [datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]

    df = pd.DataFrame({
        "open": 5900, "high": 5903, "low": 5897, "close": 5901,
        "volume": 5000, "atr": 4.0,
        "liq_sweep_detected": False,
        "liq_sweep_direction": "",
        "liq_sweep_level": np.nan,
        "liq_nearest_pool_above": np.nan,
        "liq_nearest_pool_below": np.nan,
        "liq_pools_above_count": 0,
        "liq_pools_below_count": 0,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))

    # Set a sweep at bar 8
    df.iloc[8, df.columns.get_loc("liq_sweep_detected")] = True
    df.iloc[8, df.columns.get_loc("liq_sweep_direction")] = direction
    df.iloc[8, df.columns.get_loc("liq_sweep_level")] = 5895.0 if direction == "BULLISH" else 5910.0

    if direction == "BULLISH":
        df.iloc[8, df.columns.get_loc("low")] = 5893.0
        df.iloc[8, df.columns.get_loc("close")] = 5899.0
        df.iloc[8, df.columns.get_loc("volume")] = 10000
    else:
        df.iloc[8, df.columns.get_loc("high")] = 5912.0
        df.iloc[8, df.columns.get_loc("close")] = 5905.0
        df.iloc[8, df.columns.get_loc("volume")] = 10000

    return df


class TestLiquiditySweepSetup:
    """Test liquidity sweep reversal detection."""

    def test_bullish_sweep_long(self):
        df = _make_sweep_data("BULLISH")
        setup = LiquiditySweepSetup()
        context = {"instrument": "ES", "rth_start": "09:30"}
        signals = setup.scan(df, {"pdh": 5920, "pdl": 5880}, context)
        long_sigs = [s for s in signals if s.direction == Direction.LONG]
        assert len(long_sigs) >= 1
        assert long_sigs[0].setup_type == SetupType.LIQUIDITY_SWEEP

    def test_bearish_sweep_short(self):
        df = _make_sweep_data("BEARISH")
        setup = LiquiditySweepSetup()
        context = {"instrument": "ES", "rth_start": "09:30"}
        signals = setup.scan(df, {"pdh": 5920, "pdl": 5880}, context)
        short_sigs = [s for s in signals if s.direction == Direction.SHORT]
        assert len(short_sigs) >= 1

    def test_no_sweep_no_signal(self):
        n = 20
        timestamps = [datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        df = pd.DataFrame({
            "open": 5900, "high": 5903, "low": 5897, "close": 5901,
            "volume": 5000, "atr": 4.0,
            "liq_sweep_detected": False, "liq_sweep_direction": "",
            "liq_sweep_level": np.nan,
            "liq_nearest_pool_above": np.nan, "liq_nearest_pool_below": np.nan,
            "liq_pools_above_count": 0, "liq_pools_below_count": 0,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        setup = LiquiditySweepSetup()
        signals = setup.scan(df, {}, {"instrument": "ES"})
        assert len(signals) == 0

    def test_score_has_mtf(self):
        df = _make_sweep_data("BULLISH")
        setup = LiquiditySweepSetup()
        context = {"instrument": "ES", "rth_start": "09:30", "mtf_confluence": "MODERATE"}
        signals = setup.scan(df, {"pdh": 5920}, context)
        for sig in signals:
            assert "mtf_confluence" in sig.score_breakdown

    def test_missing_columns(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "atr"])
        df.index.name = "timestamp"
        setup = LiquiditySweepSetup()
        assert setup.scan(df, {}, {"instrument": "ES"}) == []

    def test_backtest_params(self):
        setup = LiquiditySweepSetup(stop_buffer_atr=0.5, min_rr=2.0)
        params = setup.backtest_params()
        assert params["stop_buffer_atr"] == 0.5
        assert params["min_rr"] == 2.0
