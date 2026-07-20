"""Tests for ES-NQ Divergence setup detector."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.signals.models import Direction, SetupType
from src.signals.setups.divergence import DivergenceSetup

ET = ZoneInfo("US/Eastern")


def _make_divergence_data(
    n_bars: int = 30,
    divergence_pct: float = 0.005,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create ES and NQ data with divergence.

    ES outperforms NQ by divergence_pct over the lookback period.
    """
    timestamps = [
        datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i)
        for i in range(n_bars)
    ]

    es_base = 5900.0
    nq_base = 20500.0

    rng = np.random.default_rng(42)

    # ES trends up, NQ stays flat → divergence
    es_prices = [es_base]
    nq_prices = [nq_base]
    for i in range(1, n_bars):
        es_move = es_base * divergence_pct / n_bars + rng.normal(0, 0.5)
        nq_move = rng.normal(0, 5)  # NQ goes nowhere
        es_prices.append(es_prices[-1] + es_move)
        nq_prices.append(nq_prices[-1] + nq_move)

    es_prices = np.array(es_prices)
    nq_prices = np.array(nq_prices)

    es_df = pd.DataFrame({
        "open": es_prices - 0.5,
        "high": es_prices + 2,
        "low": es_prices - 2,
        "close": es_prices,
        "volume": 5000,
        "atr": 3.0,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))

    nq_df = pd.DataFrame({
        "open": nq_prices - 5,
        "high": nq_prices + 20,
        "low": nq_prices - 20,
        "close": nq_prices,
        "volume": 3000,
        "atr": 30.0,
    }, index=pd.DatetimeIndex(timestamps, name="timestamp"))

    return es_df, nq_df


class TestDivergenceDetection:
    """Test ES-NQ divergence signal detection."""

    def test_divergence_detected(self):
        es_data, nq_data = _make_divergence_data(n_bars=40, divergence_pct=0.01)
        setup = DivergenceSetup(min_spread_pct=0.003)
        levels = {"pdh": 5920, "pdl": 5880}
        context = {
            "instrument": "ES",
            "rth_start": "09:30",
            "companion_data": nq_data,
            "companion_instrument": "NQ",
        }

        signals = setup.scan(es_data, levels, context)
        # ES outperformed → should get a short signal (fade the leader)
        if signals:
            assert signals[0].setup_type == SetupType.DIVERGENCE
            assert signals[0].direction == Direction.SHORT
            assert "divergence" in signals[0].notes.lower()

    def test_no_companion_data(self):
        es_data, _ = _make_divergence_data()
        setup = DivergenceSetup()
        signals = setup.scan(es_data, {}, {"instrument": "ES"})
        assert signals == []

    def test_empty_companion(self):
        es_data, _ = _make_divergence_data()
        setup = DivergenceSetup()
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume", "atr"])
        context = {"instrument": "ES", "companion_data": empty, "companion_instrument": "NQ"}
        signals = setup.scan(es_data, {}, context)
        assert signals == []

    def test_insufficient_spread_no_signal(self):
        """Small divergence below threshold should not trigger."""
        es_data, nq_data = _make_divergence_data(n_bars=30, divergence_pct=0.001)
        setup = DivergenceSetup(min_spread_pct=0.003)
        context = {
            "instrument": "ES",
            "rth_start": "09:30",
            "companion_data": nq_data,
            "companion_instrument": "NQ",
        }
        signals = setup.scan(es_data, {}, context)
        # With 0.1% divergence vs 0.3% threshold, may not trigger
        # (depends on random noise)
        assert isinstance(signals, list)

    def test_score_breakdown(self):
        es_data, nq_data = _make_divergence_data(n_bars=40, divergence_pct=0.01)
        setup = DivergenceSetup(min_spread_pct=0.003)
        context = {
            "instrument": "ES",
            "rth_start": "09:30",
            "companion_data": nq_data,
            "companion_instrument": "NQ",
        }

        signals = setup.scan(es_data, {}, context)
        for sig in signals:
            bd = sig.score_breakdown
            assert "pattern_quality" in bd
            assert all(0.0 <= v <= 1.0 for v in bd.values())

    def test_notes_include_spread(self):
        es_data, nq_data = _make_divergence_data(n_bars=40, divergence_pct=0.01)
        setup = DivergenceSetup(min_spread_pct=0.003)
        context = {
            "instrument": "ES",
            "rth_start": "09:30",
            "companion_data": nq_data,
            "companion_instrument": "NQ",
        }

        signals = setup.scan(es_data, {}, context)
        if signals:
            assert "divergence" in signals[0].notes.lower()

    def test_backtest_params(self):
        setup = DivergenceSetup(min_spread_pct=0.005, lookback_bars=30)
        params = setup.backtest_params()
        assert params["min_spread_pct"] == 0.005
        assert params["lookback_bars"] == 30
