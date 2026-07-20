"""Tests for key level calculations."""

from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.data.levels import (
    calculate_previous_day_levels,
    calculate_overnight_levels,
    calculate_opening_range,
    calculate_round_numbers,
    calculate_key_levels,
    KeyLevels,
)

ET = ZoneInfo("US/Eastern")


def _make_two_day_data() -> pd.DataFrame:
    """Create 2 days of 5-min ES data for level testing."""
    bars = []
    # Day 1 (March 12): RTH 9:30-16:00 = 78 bars
    base_price = 5900.0
    for i in range(78):
        t = datetime(2026, 3, 12, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i)
        # Create a range: low ~5880, high ~5925, close at 5910
        p = base_price + np.sin(i / 10) * 20
        bars.append({
            "timestamp": t,
            "open": p - 1,
            "high": p + 3,
            "low": p - 3,
            "close": p,
            "volume": 5000,
        })

    # Overnight session (March 12 16:05 to March 13 9:25)
    for i in range(20):
        t = datetime(2026, 3, 12, 16, 5, tzinfo=ET) + timedelta(minutes=30 * i)
        p = 5905 + np.sin(i / 5) * 8
        bars.append({
            "timestamp": t,
            "open": p - 0.5,
            "high": p + 2,
            "low": p - 2,
            "close": p,
            "volume": 1000,
        })

    # Day 2 (March 13): RTH 9:30 - partial
    for i in range(30):
        t = datetime(2026, 3, 13, 9, 30, tzinfo=ET) + timedelta(minutes=5 * i)
        p = 5910 + i * 0.5
        bars.append({
            "timestamp": t,
            "open": p - 1,
            "high": p + 2,
            "low": p - 2,
            "close": p,
            "volume": 6000,
        })

    df = pd.DataFrame(bars).set_index("timestamp")
    df.index.name = "timestamp"
    return df


@pytest.fixture
def two_day_data() -> pd.DataFrame:
    return _make_two_day_data()


class TestPreviousDayLevels:
    """Test PDH/PDL/PDC calculation."""

    def test_pdh_is_max_high(self, two_day_data):
        pdh, pdl, pdc = calculate_previous_day_levels(two_day_data, date(2026, 3, 13))
        day1_rth = two_day_data[two_day_data.index.date == date(2026, 3, 12)]
        day1_rth = day1_rth.between_time("09:30", "16:00")
        assert pdh == day1_rth["high"].max()

    def test_pdl_is_min_low(self, two_day_data):
        pdh, pdl, pdc = calculate_previous_day_levels(two_day_data, date(2026, 3, 13))
        day1_rth = two_day_data[two_day_data.index.date == date(2026, 3, 12)]
        day1_rth = day1_rth.between_time("09:30", "16:00")
        assert pdl == day1_rth["low"].min()

    def test_pdc_is_last_close(self, two_day_data):
        pdh, pdl, pdc = calculate_previous_day_levels(two_day_data, date(2026, 3, 13))
        day1_rth = two_day_data[two_day_data.index.date == date(2026, 3, 12)]
        day1_rth = day1_rth.between_time("09:30", "16:00")
        assert pdc == day1_rth["close"].iloc[-1]

    def test_no_previous_day_raises(self, two_day_data):
        with pytest.raises(ValueError, match="No.*trading data before"):
            calculate_previous_day_levels(two_day_data, date(2026, 3, 11))


class TestOvernightLevels:
    """Test ONH/ONL calculation."""

    def test_overnight_levels_exist(self, two_day_data):
        onh, onl = calculate_overnight_levels(two_day_data, date(2026, 3, 13))
        assert onh is not None
        assert onl is not None

    def test_onh_gte_onl(self, two_day_data):
        onh, onl = calculate_overnight_levels(two_day_data, date(2026, 3, 13))
        assert onh >= onl

    def test_no_overnight_returns_none(self):
        """If there's no ETH data, should return None."""
        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 13, 10, 0, tzinfo=ET)],
            name="timestamp",
        )
        df = pd.DataFrame(
            {"open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0], "volume": [1000]},
            index=idx,
        )
        onh, onl = calculate_overnight_levels(df, date(2026, 3, 13))
        assert onh is None
        assert onl is None


class TestOpeningRange:
    """Test opening range calculation."""

    def test_or_high_low(self, two_day_data):
        or_high, or_low = calculate_opening_range(two_day_data, date(2026, 3, 13), or_minutes=15)
        assert or_high is not None
        assert or_low is not None
        assert or_high >= or_low

    def test_or_uses_first_n_minutes(self, two_day_data):
        # 15 min OR with 5-min bars = first 3 RTH bars
        or_high, or_low = calculate_opening_range(two_day_data, date(2026, 3, 13), or_minutes=15)
        day2 = two_day_data[two_day_data.index.date == date(2026, 3, 13)]
        rth_bars = day2[day2.index.time >= pd.Timestamp("09:30").time()]
        first_3 = rth_bars.iloc[:3]
        assert or_high == first_3["high"].max()
        assert or_low == first_3["low"].min()

    def test_or_30_min(self, two_day_data):
        or_high_30, or_low_30 = calculate_opening_range(two_day_data, date(2026, 3, 13), or_minutes=30)
        or_high_15, or_low_15 = calculate_opening_range(two_day_data, date(2026, 3, 13), or_minutes=15)
        # 30-min OR should be >= 15-min OR range
        assert or_high_30 >= or_high_15 or abs(or_high_30 - or_high_15) < 1e-10
        assert or_low_30 <= or_low_15 or abs(or_low_30 - or_low_15) < 1e-10

    def test_no_data_returns_none(self):
        idx = pd.DatetimeIndex(
            [datetime(2026, 3, 12, 10, 0, tzinfo=ET)],
            name="timestamp",
        )
        df = pd.DataFrame(
            {"open": [100.0], "high": [105.0], "low": [95.0], "close": [102.0], "volume": [1000]},
            index=idx,
        )
        or_high, or_low = calculate_opening_range(df, date(2026, 3, 13))
        assert or_high is None
        assert or_low is None


class TestRoundNumbers:
    """Test round number level calculation."""

    def test_es_round_numbers(self):
        levels = calculate_round_numbers(5917.0, "ES")
        assert 5900 in levels
        assert 5950 in levels
        assert all(l % 50 == 0 for l in levels)

    def test_nq_round_numbers(self):
        levels = calculate_round_numbers(20750.0, "NQ")
        assert 20500 in levels
        assert 21000 in levels
        assert all(l % 500 == 0 for l in levels)

    def test_gc_round_numbers(self):
        levels = calculate_round_numbers(3065.0, "GC")
        assert 3050 in levels
        assert 3100 in levels

    def test_levels_sorted(self):
        levels = calculate_round_numbers(5917.0, "ES")
        assert levels == sorted(levels)

    def test_default_n_levels(self):
        levels = calculate_round_numbers(5917.0, "ES", n_levels=3)
        assert len(levels) == 7  # 3 below + current + 3 above


class TestKeyLevelsIntegration:
    """Test full key levels calculation."""

    def test_calculate_key_levels(self, two_day_data):
        kl = calculate_key_levels(
            two_day_data, date(2026, 3, 13), "ES",
            or_minutes=15,
        )
        assert isinstance(kl, KeyLevels)
        assert kl.instrument == "ES"
        assert kl.pdh > 0
        assert kl.pdl > 0
        assert kl.pdc > 0
        assert kl.pdh >= kl.pdl

    def test_to_dict(self, two_day_data):
        kl = calculate_key_levels(two_day_data, date(2026, 3, 13), "ES")
        d = kl.to_dict()
        assert "pdh" in d
        assert "pdl" in d
        assert "pdc" in d
        assert "onh" in d
        assert "onl" in d

    def test_all_levels(self, two_day_data):
        kl = calculate_key_levels(two_day_data, date(2026, 3, 13), "ES")
        levels = kl.all_levels()
        names = [name for name, _ in levels]
        assert "pdh" in names
        assert "pdl" in names
        assert "pdc" in names
