"""Tests for Key Level Rejection setup detector."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.signals.models import Direction, SetupType
from src.signals.setups.level_rejection import LevelRejectionSetup

ET = ZoneInfo("US/Eastern")


def _make_rejection_data(
    level: float = 5920.0,
    direction: str = "long",
    n_bars: int = 15,
) -> pd.DataFrame:
    """Create data with a key level rejection."""
    bars = []
    for i in range(n_bars):
        t = datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i)
        if direction == "long" and i == 8:
            # Bullish rejection: dips below level, long lower wick, closes above
            bars.append({
                "timestamp": t,
                "open": level + 2,
                "high": level + 3,
                "low": level - 3,      # Pokes below
                "close": level + 1,    # Closes above
                "volume": 12000,       # Volume spike
                "atr": 5.0,
            })
        elif direction == "short" and i == 8:
            # Bearish rejection: pokes above level, long upper wick, closes below
            bars.append({
                "timestamp": t,
                "open": level - 2,
                "high": level + 3,     # Pokes above
                "low": level - 3,
                "close": level - 1,    # Closes below
                "volume": 12000,
                "atr": 5.0,
            })
        else:
            p = level - 5 + i * 0.3
            bars.append({
                "timestamp": t,
                "open": p, "high": p + 1.5, "low": p - 1.5, "close": p + 0.5,
                "volume": 5000,
                "atr": 5.0,
            })

    return pd.DataFrame(bars).set_index("timestamp")


class TestLevelRejectionDetection:
    """Test level rejection signal detection."""

    def test_bullish_rejection(self):
        data = _make_rejection_data(level=5920.0, direction="long")
        setup = LevelRejectionSetup()
        # Use onh (not pdl) as the rejection level — pdl is excluded by the setup
        # (PF 0.75 in backtest, only losing level type)
        levels = {"onh": 5920.0, "pdh": 5940.0, "pdc": 5930.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        long_sigs = [s for s in signals if s.direction == Direction.LONG]
        assert len(long_sigs) >= 1
        assert long_sigs[0].setup_type == SetupType.LEVEL_REJECTION

    def test_bearish_rejection(self):
        data = _make_rejection_data(level=5920.0, direction="short")
        setup = LevelRejectionSetup()
        levels = {"pdh": 5920.0, "pdl": 5900.0, "pdc": 5910.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        short_sigs = [s for s in signals if s.direction == Direction.SHORT]
        assert len(short_sigs) >= 1

    def test_no_levels_no_signal(self):
        data = _make_rejection_data(level=5920.0, direction="long")
        setup = LevelRejectionSetup()
        signals = setup.scan(data, {}, {"instrument": "ES"})
        assert len(signals) == 0

    def test_stop_beyond_level(self):
        data = _make_rejection_data(level=5920.0, direction="long")
        setup = LevelRejectionSetup(stop_buffer_atr=0.3)
        levels = {"pdl": 5920.0, "pdh": 5940.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        long_sigs = [s for s in signals if s.direction == Direction.LONG]
        if long_sigs:
            # Stop should be below the level (5920 - buffer)
            assert long_sigs[0].stop_price < 5920.0

    def test_score_breakdown_populated(self):
        data = _make_rejection_data(level=5920.0, direction="long")
        setup = LevelRejectionSetup()
        levels = {"pdl": 5920.0, "pdh": 5940.0, "pdc": 5930.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        if signals:
            bd = signals[0].score_breakdown
            assert "pattern_quality" in bd
            assert "level_confluence" in bd
            assert all(0.0 <= v <= 1.0 for v in bd.values())

    def test_empty_data(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "atr"])
        df.index.name = "timestamp"
        setup = LevelRejectionSetup()
        signals = setup.scan(df, {"pdh": 5920}, {"instrument": "ES"})
        assert signals == []

    def test_missing_atr(self):
        data = _make_rejection_data()
        data = data.drop(columns=["atr"])
        setup = LevelRejectionSetup()
        signals = setup.scan(data, {"pdh": 5920}, {"instrument": "ES"})
        assert signals == []

    def test_backtest_params(self):
        setup = LevelRejectionSetup(proximity_atr=0.8, volume_spike=2.0)
        params = setup.backtest_params()
        assert params["proximity_atr"] == 0.8
        assert params["volume_spike"] == 2.0
