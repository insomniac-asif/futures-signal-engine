"""Tests for all indicator modules against known values."""

from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.indicators.ema import ema, add_emas
from src.indicators.vwap import add_vwap, vwap_distance
from src.indicators.atr import true_range, atr, add_atr
from src.indicators.rsi import rsi, add_rsi
from src.indicators.volume_profile import calculate_volume_profile, VolumeProfile
from src.indicators.regime import adx, classify_regime, add_regime
from src.signals.models import Regime

ET = ZoneInfo("US/Eastern")


class TestEMA:
    """Test EMA calculations."""

    def test_ema_period_1_equals_input(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = ema(s, period=1)
        pd.testing.assert_series_equal(result, s)

    def test_ema_smoothing(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = ema(s, period=3)
        # EMA should be smoother than raw values
        assert result.iloc[-1] < 50.0
        assert result.iloc[-1] > 30.0

    def test_ema_first_value(self):
        s = pd.Series([100.0, 110.0, 105.0])
        result = ema(s, period=3)
        # First EMA value equals first price (adjust=False)
        assert result.iloc[0] == 100.0

    def test_ema_trending_up(self):
        s = pd.Series(range(1, 21), dtype=float)
        result = ema(s, period=5)
        # In an uptrend, EMA should be below price but trending up
        assert result.iloc[-1] < s.iloc[-1]
        assert result.is_monotonic_increasing

    def test_add_emas_default(self, es_5min_data):
        df = add_emas(es_5min_data)
        assert "ema_9" in df.columns
        assert "ema_21" in df.columns
        assert "ema_50" in df.columns

    def test_add_emas_custom_periods(self, es_5min_data):
        df = add_emas(es_5min_data, periods=[5, 10])
        assert "ema_5" in df.columns
        assert "ema_10" in df.columns
        assert "ema_9" not in df.columns


class TestVWAP:
    """Test VWAP calculations."""

    def test_vwap_single_bar(self):
        """VWAP of one bar = typical price."""
        df = pd.DataFrame(
            {"open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0], "volume": [1000]},
            index=pd.DatetimeIndex([datetime(2026, 3, 14, 10, 0, tzinfo=ET)], name="timestamp"),
        )
        result = add_vwap(df, bands=[])
        expected_tp = (105.0 + 95.0 + 102.0) / 3
        assert abs(result["vwap"].iloc[0] - expected_tp) < 1e-10

    def test_vwap_volume_weighted(self):
        """Higher volume bar should pull VWAP toward its price."""
        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 14, 10, 0, tzinfo=ET), datetime(2026, 3, 14, 10, 5, tzinfo=ET)],
            name="timestamp",
        )
        df = pd.DataFrame(
            {
                "open": [100.0, 110.0],
                "high": [100.0, 110.0],
                "low": [100.0, 110.0],
                "close": [100.0, 110.0],
                "volume": [100, 900],  # Second bar has 9x volume
            },
            index=idx,
        )
        result = add_vwap(df, bands=[])
        # VWAP should be much closer to 110 than 100
        assert result["vwap"].iloc[-1] > 108.0

    def test_vwap_bands_exist(self, es_5min_data):
        df = add_vwap(es_5min_data)
        assert "vwap_upper_1_0" in df.columns
        assert "vwap_lower_1_0" in df.columns
        assert "vwap_upper_2_0" in df.columns
        assert "vwap_lower_2_0" in df.columns

    def test_vwap_bands_symmetric(self, es_5min_data):
        df = add_vwap(es_5min_data, bands=[1.0])
        # Upper - VWAP should equal VWAP - Lower
        upper_dist = df["vwap_upper_1_0"] - df["vwap"]
        lower_dist = df["vwap"] - df["vwap_lower_1_0"]
        np.testing.assert_array_almost_equal(upper_dist.values, lower_dist.values)

    def test_vwap_distance_requires_atr(self, es_5min_data):
        df = add_vwap(es_5min_data, bands=[])
        df = add_atr(df)
        dist = vwap_distance(df)
        # Should be a numeric series
        assert dist.dtype == float or np.issubdtype(dist.dtype, np.floating)


class TestATR:
    """Test ATR calculations."""

    def test_true_range_no_gap(self):
        """TR with no gap = high - low."""
        df = pd.DataFrame(
            {
                "open": [100.0, 102.0],
                "high": [105.0, 108.0],
                "low": [98.0, 100.0],
                "close": [103.0, 106.0],
            }
        )
        tr = true_range(df)
        # First bar: high - low = 7
        assert abs(tr.iloc[0] - 7.0) < 1e-10
        # Second bar: max(108-100, |108-103|, |100-103|) = max(8, 5, 3) = 8
        assert abs(tr.iloc[1] - 8.0) < 1e-10

    def test_true_range_gap_up(self):
        """TR accounts for gap up (high - prev close)."""
        df = pd.DataFrame(
            {
                "open": [100.0, 112.0],
                "high": [105.0, 115.0],
                "low": [98.0, 110.0],
                "close": [103.0, 113.0],
            }
        )
        tr = true_range(df)
        # Second bar: max(115-110, |115-103|, |110-103|) = max(5, 12, 7) = 12
        assert abs(tr.iloc[1] - 12.0) < 1e-10

    def test_true_range_gap_down(self):
        """TR accounts for gap down (prev close - low)."""
        df = pd.DataFrame(
            {
                "open": [100.0, 88.0],
                "high": [105.0, 92.0],
                "low": [98.0, 86.0],
                "close": [103.0, 90.0],
            }
        )
        tr = true_range(df)
        # Second bar: max(92-86, |92-103|, |86-103|) = max(6, 11, 17) = 17
        assert abs(tr.iloc[1] - 17.0) < 1e-10

    def test_atr_positive(self, es_5min_data):
        result = atr(es_5min_data)
        assert (result.dropna() > 0).all()

    def test_add_atr(self, es_5min_data):
        df = add_atr(es_5min_data)
        assert "atr" in df.columns
        assert (df["atr"].dropna() > 0).all()

    def test_atr_smoothing(self, es_5min_data):
        """ATR should be smoother than raw True Range."""
        tr = true_range(es_5min_data)
        atr_vals = atr(es_5min_data)
        # ATR std should be less than TR std (smoother)
        assert atr_vals.std() < tr.std()


class TestRSI:
    """Test RSI calculations."""

    def test_rsi_range(self, es_5min_data):
        result = rsi(es_5min_data["close"])
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_rsi_pure_uptrend(self):
        """Pure uptrend should have RSI near 100."""
        s = pd.Series(range(1, 51), dtype=float)
        result = rsi(s, period=14)
        assert result.iloc[-1] > 90

    def test_rsi_pure_downtrend(self):
        """Pure downtrend should have RSI near 0."""
        s = pd.Series(range(50, 0, -1), dtype=float)
        result = rsi(s, period=14)
        assert result.iloc[-1] < 10

    def test_rsi_flat(self):
        """Alternating small moves should have RSI near 50."""
        # Alternating +1/-1 gives equal gains and losses → RSI ≈ 50
        s = pd.Series([100.0 + (i % 2) for i in range(50)])
        result = rsi(s, period=14)
        assert 40 < result.iloc[-1] < 60

    def test_add_rsi(self, es_5min_data):
        df = add_rsi(es_5min_data)
        assert "rsi" in df.columns


class TestVolumeProfile:
    """Test volume profile calculations."""

    def test_poc_at_highest_volume(self):
        """POC should be at the price level with most volume."""
        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 14, 10, i * 5, tzinfo=ET) for i in range(5)],
            name="timestamp",
        )
        df = pd.DataFrame(
            {
                "open": [100.0, 105.0, 110.0, 105.0, 100.0],
                "high": [102.0, 107.0, 112.0, 107.0, 102.0],
                "low": [98.0, 103.0, 108.0, 103.0, 98.0],
                "close": [101.0, 106.0, 111.0, 104.0, 99.0],
                "volume": [100, 100, 5000, 100, 100],  # Most volume at high prices
            },
            index=idx,
        )
        vp = calculate_volume_profile(df, n_bins=20)
        # POC should be near 110 (where the big volume bar was)
        assert vp.poc > 106

    def test_value_area_contains_poc(self):
        """VAH and VAL should bracket POC."""
        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 14, 10, i * 5, tzinfo=ET) for i in range(10)],
            name="timestamp",
        )
        prices = np.linspace(100, 110, 10)
        df = pd.DataFrame(
            {
                "open": prices,
                "high": prices + 1,
                "low": prices - 1,
                "close": prices + 0.5,
                "volume": [1000] * 10,
            },
            index=idx,
        )
        vp = calculate_volume_profile(df)
        assert vp.val <= vp.poc <= vp.vah

    def test_single_bar_profile(self):
        """Single bar should have POC = VAH = VAL."""
        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 14, 10, 0, tzinfo=ET)],
            name="timestamp",
        )
        df = pd.DataFrame(
            {"open": [100.0], "high": [100.0], "low": [100.0], "close": [100.0], "volume": [1000]},
            index=idx,
        )
        vp = calculate_volume_profile(df)
        assert vp.poc == vp.vah == vp.val == 100.0


class TestRegime:
    """Test regime classification."""

    def test_trending_market(self):
        """Strong trend should classify as TRENDING."""
        n = 100
        prices = np.cumsum(np.ones(n) * 2) + 5000  # Strong uptrend
        noise = np.random.default_rng(42).normal(0, 0.3, n)
        prices += noise

        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)],
            name="timestamp",
        )
        df = pd.DataFrame(
            {
                "open": prices - 0.5,
                "high": prices + 1,
                "low": prices - 1,
                "close": prices,
                "volume": [5000] * n,
            },
            index=idx,
        )
        regimes = classify_regime(df)
        # Last portion should be TRENDING
        assert regimes.iloc[-1] == Regime.TRENDING.value

    def test_ranging_market(self):
        """Random walk around a mean should not classify as TRENDING."""
        n = 200
        rng = np.random.default_rng(123)
        # Mean-reverting: random noise around 5900, no drift
        prices = 5900 + rng.normal(0, 1, n).cumsum() * 0.1

        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 14, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i) for i in range(n)],
            name="timestamp",
        )
        df = pd.DataFrame(
            {
                "open": prices - 0.5,
                "high": prices + 2,
                "low": prices - 2,
                "close": prices,
                "volume": [5000] * n,
            },
            index=idx,
        )
        regimes = classify_regime(df)
        # At least some bars should NOT be trending
        non_trending = (regimes != Regime.TRENDING.value).sum()
        assert non_trending > n * 0.3

    def test_add_regime_columns(self, es_5min_data):
        df = add_regime(es_5min_data)
        assert "adx" in df.columns
        assert "regime" in df.columns

    def test_adx_range(self, es_5min_data):
        result = adx(es_5min_data)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()
