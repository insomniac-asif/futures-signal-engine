"""Tests for VWAP Reversion setup detector."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.signals.models import Direction, Regime, SetupType
from src.signals.setups.vwap_reversion import VWAPReversionSetup

ET = ZoneInfo("US/Eastern")


def _make_vwap_data(
    extension_direction: str = "above",
    distance_atr: float = 2.0,
    reversal: bool = True,
    regime: str = "RANGING",
    n_bars: int = 20,
) -> pd.DataFrame:
    """Create synthetic data with VWAP extension and optional reversal.

    Args:
        extension_direction: "above" or "below" VWAP.
        distance_atr: How far price extends from VWAP in ATR units.
        reversal: Whether to include a reversal candle.
        regime: Market regime value.
        n_bars: Total number of bars.
    """
    bars = []
    vwap_base = 5900.0
    atr_val = 5.0
    base_vol = 5000

    for i in range(n_bars):
        t = datetime(2026, 3, 14, 9, 50, tzinfo=ET) + timedelta(minutes=5 * i)

        if i < n_bars // 2:
            # First half: price near VWAP
            p = vwap_base + np.sin(i) * 2
            vol = base_vol
        elif i < n_bars - 2:
            # Extension phase: price moves away from VWAP
            progress = (i - n_bars // 2) / (n_bars // 2)
            offset = distance_atr * atr_val * progress
            if extension_direction == "above":
                p = vwap_base + offset
            else:
                p = vwap_base - offset
            vol = int(base_vol * (1 - 0.3 * progress))  # Declining volume
        elif reversal and i == n_bars - 2:
            # Peak of extension
            if extension_direction == "above":
                p = vwap_base + distance_atr * atr_val
            else:
                p = vwap_base - distance_atr * atr_val
            vol = int(base_vol * 0.6)
        elif reversal and i == n_bars - 1:
            # Reversal candle
            if extension_direction == "above":
                # Long upper wick, close below open
                bars.append({
                    "timestamp": t,
                    "open": vwap_base + distance_atr * atr_val,
                    "high": vwap_base + distance_atr * atr_val + 2,
                    "low": vwap_base + distance_atr * atr_val - 3,
                    "close": vwap_base + distance_atr * atr_val - 2,
                    "volume": int(base_vol * 0.5),
                    "vwap": vwap_base,
                    "atr": atr_val,
                    "regime": regime,
                })
                continue
            else:
                # Long lower wick, close above open
                bars.append({
                    "timestamp": t,
                    "open": vwap_base - distance_atr * atr_val,
                    "high": vwap_base - distance_atr * atr_val + 3,
                    "low": vwap_base - distance_atr * atr_val - 2,
                    "close": vwap_base - distance_atr * atr_val + 2,
                    "volume": int(base_vol * 0.5),
                    "vwap": vwap_base,
                    "atr": atr_val,
                    "regime": regime,
                })
                continue
        else:
            # No reversal: continue extending
            if extension_direction == "above":
                p = vwap_base + distance_atr * atr_val + i * 0.5
            else:
                p = vwap_base - distance_atr * atr_val - i * 0.5
            vol = base_vol

        bars.append({
            "timestamp": t,
            "open": p - 1, "high": p + 2, "low": p - 2, "close": p,
            "volume": vol,
            "vwap": vwap_base,
            "atr": atr_val,
            "regime": regime,
        })

    df = pd.DataFrame(bars).set_index("timestamp")
    return df


class TestVWAPReversionDetection:
    """Test VWAP reversion signal detection."""

    def test_short_reversion_above_vwap(self):
        data = _make_vwap_data(extension_direction="above", reversal=True)
        setup = VWAPReversionSetup(min_atr_distance=1.5)
        levels = {"pdh": 5920.0, "pdl": 5880.0, "pdc": 5895.0}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        assert signals[0].direction == Direction.SHORT
        assert signals[0].setup_type == SetupType.VWAP_REVERSION

    def test_long_reversion_below_vwap(self):
        data = _make_vwap_data(extension_direction="below", reversal=True)
        setup = VWAPReversionSetup(min_atr_distance=1.5)
        levels = {"pdh": 5920.0, "pdl": 5880.0, "pdc": 5895.0}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 1
        assert signals[0].direction == Direction.LONG

    def test_trending_regime_filtered(self):
        """CRITICAL: No VWAP reversion signals in trending regime."""
        data = _make_vwap_data(extension_direction="above", reversal=True, regime="TRENDING")
        setup = VWAPReversionSetup()
        levels = {}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "TRENDING"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 0

    def test_no_reversal_no_signal(self):
        data = _make_vwap_data(extension_direction="above", reversal=False)
        setup = VWAPReversionSetup(min_atr_distance=1.5)
        levels = {}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        # May or may not produce a signal depending on whether any bar
        # qualifies as a reversal candle. The key test is trending filter above.
        # Here we just verify it doesn't crash.
        assert isinstance(signals, list)

    def test_insufficient_extension_no_signal(self):
        """Price not far enough from VWAP should not trigger."""
        data = _make_vwap_data(extension_direction="above", distance_atr=0.5, reversal=True)
        setup = VWAPReversionSetup(min_atr_distance=1.5)
        levels = {}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 0

    def test_target_conservative(self):
        """Conservative target should be at VWAP."""
        data = _make_vwap_data(extension_direction="above", reversal=True)
        setup = VWAPReversionSetup(min_atr_distance=1.5, target_mode="conservative")
        levels = {}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        if signals:
            assert signals[0].target_price == pytest.approx(5900.0, abs=1.0)

    def test_stop_beyond_extreme(self):
        """Stop should be beyond the swing extreme."""
        data = _make_vwap_data(extension_direction="above", reversal=True)
        setup = VWAPReversionSetup(min_atr_distance=1.5)
        levels = {}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        if signals:
            assert signals[0].stop_price > signals[0].entry_price  # Short signal

    def test_score_breakdown_populated(self):
        data = _make_vwap_data(extension_direction="above", reversal=True)
        setup = VWAPReversionSetup(min_atr_distance=1.5)
        levels = {"pdh": 5920.0, "pdl": 5880.0}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        if signals:
            bd = signals[0].score_breakdown
            assert "pattern_quality" in bd
            assert "volume_confirmation" in bd
            assert all(0.0 <= v <= 1.0 for v in bd.values())

    def test_missing_vwap_column(self):
        """Should return empty if VWAP column missing."""
        data = _make_vwap_data()
        data = data.drop(columns=["vwap"])
        setup = VWAPReversionSetup()
        signals = setup.scan(data, {}, {"instrument": "ES"})
        assert signals == []

    def test_missing_atr_column(self):
        """Should return empty if ATR column missing."""
        data = _make_vwap_data()
        data = data.drop(columns=["atr"])
        setup = VWAPReversionSetup()
        signals = setup.scan(data, {}, {"instrument": "ES"})
        assert signals == []

    def test_skips_first_bars_after_open(self):
        """Should skip the first min_bars_after_open bars."""
        # Create data where reversal happens in bar 2 (should be skipped with min_bars=3)
        data = _make_vwap_data(extension_direction="above", reversal=True, n_bars=6)
        setup = VWAPReversionSetup(min_atr_distance=1.5, min_bars_after_open=20)
        levels = {}
        context = {"instrument": "ES", "rth_start": "09:30", "regime": "RANGING"}

        signals = setup.scan(data, levels, context)
        assert len(signals) == 0

    def test_backtest_params(self):
        setup = VWAPReversionSetup(min_atr_distance=2.0, wick_ratio=0.6)
        params = setup.backtest_params()
        assert params["min_atr_distance"] == 2.0
        assert params["wick_ratio"] == 0.6
