"""Tests for FVG Rebalance setup detector."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.indicators.fvg import add_fvg
from src.indicators.atr import add_atr
from src.indicators.market_structure import add_market_structure
from src.signals.models import Direction, SetupType
from src.signals.setups.fvg_rebalance import FVGRebalanceSetup

ET = ZoneInfo("US/Eastern")


def _make_fvg_rebalance_data() -> pd.DataFrame:
    """Create data with an FVG and price pulling back into it."""
    n = 25
    timestamps = [datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
    prices = np.full(n, 5900.0)
    opens = prices.copy()
    highs = prices + 2.0
    lows = prices - 2.0
    closes = prices + 0.5

    # Create bullish FVG at bars 3-5: bar 3 high < bar 5 low
    highs[3] = 5902.0
    lows[5] = 5905.0
    highs[5] = 5910.0
    closes[5] = 5908.0
    opens[5] = 5906.0

    # Bars 6-10: price continues up
    for i in range(6, 11):
        closes[i] = 5910 + (i - 6) * 0.5
        opens[i] = closes[i] - 0.5
        highs[i] = closes[i] + 1
        lows[i] = closes[i] - 1

    # Bars 11-15: price pulls back into FVG zone with rejection candle
    for i in range(11, 15):
        closes[i] = 5908 - (i - 11) * 1.0
        opens[i] = closes[i] + 0.5
        highs[i] = opens[i] + 0.5
        lows[i] = closes[i] - 0.5

    # Bar 15: rejection candle within FVG (long lower wick)
    opens[15] = 5904.0
    highs[15] = 5905.0
    lows[15] = 5901.0
    closes[15] = 5904.5

    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": 5000,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
    df = add_atr(df)
    df = add_fvg(df)
    df = add_market_structure(df, swing_lookback=3)
    return df


class TestFVGRebalanceSetup:
    """Test FVG rebalance signal detection."""

    def test_scan_returns_list(self):
        df = _make_fvg_rebalance_data()
        setup = FVGRebalanceSetup()
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "TRENDING"}
        signals = setup.scan(df, {"pdh": 5920, "pdl": 5880}, context)
        assert isinstance(signals, list)

    def test_signal_type(self):
        df = _make_fvg_rebalance_data()
        setup = FVGRebalanceSetup()
        context = {"instrument": "ES", "rth_start": "09:30"}
        signals = setup.scan(df, {}, context)
        for sig in signals:
            assert sig.setup_type == SetupType.FVG_REBALANCE

    def test_choppy_regime_filtered(self):
        df = _make_fvg_rebalance_data()
        setup = FVGRebalanceSetup()
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "CHOPPY"}
        signals = setup.scan(df, {}, context)
        assert len(signals) == 0

    def test_missing_columns(self):
        n = 20
        timestamps = [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)]
        df = pd.DataFrame({
            "open": 5900, "high": 5902, "low": 5898, "close": 5901, "volume": 5000,
        }, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        setup = FVGRebalanceSetup()
        signals = setup.scan(df, {}, {"instrument": "ES"})
        assert signals == []

    def test_score_breakdown_has_mtf(self):
        df = _make_fvg_rebalance_data()
        setup = FVGRebalanceSetup()
        context = {"instrument": "ES", "rth_start": "09:30", "mtf_confluence": "STRONG"}
        signals = setup.scan(df, {}, context)
        for sig in signals:
            assert "mtf_confluence" in sig.score_breakdown

    def test_backtest_params(self):
        setup = FVGRebalanceSetup(max_fvg_age=30, min_rr=3.0)
        params = setup.backtest_params()
        assert params["max_fvg_age"] == 30
        assert params["min_rr"] == 3.0

    def test_empty_data(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "atr",
                                    "fvg_in_bullish_zone", "fvg_in_bearish_zone"])
        df.index.name = "timestamp"
        setup = FVGRebalanceSetup()
        assert setup.scan(df, {}, {"instrument": "ES"}) == []
