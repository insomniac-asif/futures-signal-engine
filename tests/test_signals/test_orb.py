"""Tests for Opening Range Breakout setup detector."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.signals.models import Direction, SetupType
from src.signals.setups.orb import ORBSetup

ET = ZoneInfo("US/Eastern")


def _make_orb_data(
    or_high: float = 5910.0,
    or_low: float = 5900.0,
    breakout_direction: str | None = "long",
    breakout_volume_mult: float = 1.5,
    n_or_bars: int = 3,
    n_post_bars: int = 10,
) -> pd.DataFrame:
    """Create synthetic data with an opening range and optional breakout.

    Args:
        or_high: OR high price.
        or_low: OR low price.
        breakout_direction: "long", "short", or None (no breakout).
        breakout_volume_mult: Volume multiplier on breakout bar vs OR average.
        n_or_bars: Number of 5-min bars in the opening range.
        n_post_bars: Number of bars after the OR period.
    """
    bars = []
    base_vol = 5000

    # OR bars: price oscillates within range
    for i in range(n_or_bars):
        t = datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i)
        mid = (or_high + or_low) / 2
        bars.append({
            "open": mid - 1, "high": or_high - 1, "low": or_low + 1,
            "close": mid + 1, "volume": base_vol,
        })
        bars[-1]["timestamp"] = t

    # Post-OR bars
    or_mid = (or_high + or_low) / 2
    for i in range(n_post_bars):
        t = datetime(2026, 3, 14, 9, 45, tzinfo=ET) + timedelta(minutes=5 * i)
        if breakout_direction == "long" and i == 2:
            # Breakout bar: close above OR high
            bars.append({
                "timestamp": t,
                "open": or_high - 1,
                "high": or_high + 5,
                "low": or_high - 2,
                "close": or_high + 3,
                "volume": int(base_vol * breakout_volume_mult),
            })
        elif breakout_direction == "short" and i == 2:
            bars.append({
                "timestamp": t,
                "open": or_low + 1,
                "high": or_low + 2,
                "low": or_low - 5,
                "close": or_low - 3,
                "volume": int(base_vol * breakout_volume_mult),
            })
        else:
            # Normal bars within OR range
            bars.append({
                "timestamp": t,
                "open": or_mid, "high": or_mid + 2, "low": or_mid - 2,
                "close": or_mid + 0.5, "volume": base_vol,
            })

    df = pd.DataFrame(bars).set_index("timestamp")
    df["atr"] = (or_high - or_low) * 0.8  # ATR slightly less than OR range
    return df


class TestORBDetection:
    """Test ORB breakout detection."""

    def test_long_breakout_detected(self):
        data = _make_orb_data(breakout_direction="long")
        setup = ORBSetup(or_minutes=15)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        assert signals[0].direction == Direction.LONG
        assert signals[0].setup_type == SetupType.ORB
        assert signals[0].entry_price > 5910.0

    def test_short_breakout_detected(self):
        data = _make_orb_data(breakout_direction="short")
        setup = ORBSetup(or_minutes=15)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        assert signals[0].direction == Direction.SHORT
        assert signals[0].entry_price < 5900.0

    def test_no_breakout_no_signal(self):
        data = _make_orb_data(breakout_direction=None)
        setup = ORBSetup(or_minutes=15)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 0

    def test_low_volume_filtered(self):
        """Breakout with insufficient volume should not trigger."""
        data = _make_orb_data(breakout_direction="long", breakout_volume_mult=0.8)
        setup = ORBSetup(or_minutes=15, volume_mult=1.2)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 0

    def test_wide_or_filtered(self):
        """OR range too wide relative to ATR should be skipped."""
        data = _make_orb_data(or_high=5950.0, or_low=5900.0, breakout_direction="long")
        # ATR is set to 0.8 * range = 40, but OR range is 50 which is > 2 * ATR(~25 if we override)
        data["atr"] = 15.0  # Force small ATR so OR range (50) > 2 * ATR (30)
        setup = ORBSetup(or_minutes=15, max_or_atr_ratio=2.0)
        levels = {"or_high": 5950.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 0

    def test_stop_conservative(self):
        """Conservative stop should be at opposite side of OR."""
        data = _make_orb_data(breakout_direction="long")
        setup = ORBSetup(or_minutes=15, stop_mode="conservative")
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        assert signals[0].stop_price == 5900.0

    def test_stop_aggressive(self):
        """Aggressive stop should be at OR midpoint."""
        data = _make_orb_data(breakout_direction="long")
        setup = ORBSetup(or_minutes=15, stop_mode="aggressive")
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        assert signals[0].stop_price == 5905.0

    def test_score_breakdown_populated(self):
        data = _make_orb_data(breakout_direction="long")
        setup = ORBSetup(or_minutes=15)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        bd = signals[0].score_breakdown
        assert "pattern_quality" in bd
        assert "level_confluence" in bd
        assert "volume_confirmation" in bd
        assert "context_alignment" in bd
        assert "risk_reward" in bd
        assert all(0.0 <= v <= 1.0 for v in bd.values())

    def test_risk_reward_positive(self):
        data = _make_orb_data(breakout_direction="long")
        setup = ORBSetup(or_minutes=15)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        assert signals[0].risk_reward > 0

    def test_only_one_breakout_per_direction(self):
        """Should only detect first breakout in each direction."""
        data = _make_orb_data(breakout_direction="long", n_post_bars=20)
        # Add another bar that breaks OR high later
        extra = pd.DataFrame(
            [{
                "open": 5915, "high": 5920, "low": 5914,
                "close": 5918, "volume": 10000, "atr": 8.0,
            }],
            index=pd.DatetimeIndex(
                [datetime(2026, 3, 14, 11, 0, tzinfo=ET)], name="timestamp"
            ),
        )
        data = pd.concat([data, extra])
        setup = ORBSetup(or_minutes=15)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30"}

        signals = setup.scan(data, levels, context)
        long_signals = [s for s in signals if s.direction == Direction.LONG]
        assert len(long_signals) == 1

    def test_empty_data(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "atr"])
        df.index.name = "timestamp"
        setup = ORBSetup()
        signals = setup.scan(df, {}, {"instrument": "ES"})
        assert signals == []

    def test_gap_and_go_noted(self):
        data = _make_orb_data(breakout_direction="long")
        setup = ORBSetup(or_minutes=15)
        levels = {"or_high": 5910.0, "or_low": 5900.0}
        context = {"instrument": "ES", "rth_start": "09:30", "gap_direction": "up"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        assert "Gap-and-go" in signals[0].notes

    def test_backtest_params(self):
        setup = ORBSetup(or_minutes=30, volume_mult=1.5)
        params = setup.backtest_params()
        assert params["or_minutes"] == 30
        assert params["volume_mult"] == 1.5
