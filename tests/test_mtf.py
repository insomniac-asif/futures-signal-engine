"""Tests for Multi-Timeframe Analysis indicator."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.indicators.mtf import add_mtf_context, _assess_confluence
from tests.conftest import make_ohlcv

ET = ZoneInfo("US/Eastern")


class TestMTFContext:
    """Test multi-timeframe context columns."""

    def test_adds_all_columns(self):
        df = make_ohlcv(n_bars=100, start_price=5900, start_time=datetime(2026, 3, 14, 9, 30, tzinfo=ET))
        result = add_mtf_context(df)
        assert "mtf_15m_structure" in result.columns
        assert "mtf_1h_structure" in result.columns
        assert "mtf_confluence" in result.columns

    def test_confluence_values(self):
        df = make_ohlcv(n_bars=100, start_price=5900, start_time=datetime(2026, 3, 14, 9, 30, tzinfo=ET))
        result = add_mtf_context(df)
        valid = {"STRONG", "MODERATE", "WEAK", "CONFLICTING"}
        assert set(result["mtf_confluence"].unique()).issubset(valid)

    def test_structure_direction_values(self):
        df = make_ohlcv(n_bars=100, start_price=5900, start_time=datetime(2026, 3, 14, 9, 30, tzinfo=ET))
        result = add_mtf_context(df)
        valid = {"BULLISH", "BEARISH", "NEUTRAL"}
        assert set(result["mtf_15m_structure"].unique()).issubset(valid)

    def test_short_data_defaults(self):
        df = make_ohlcv(n_bars=10, start_price=5900, start_time=datetime(2026, 3, 14, 9, 30, tzinfo=ET))
        result = add_mtf_context(df)
        assert (result["mtf_confluence"] == "WEAK").all()

    def test_preserves_length(self):
        df = make_ohlcv(n_bars=80, start_price=5900, start_time=datetime(2026, 3, 14, 9, 30, tzinfo=ET))
        result = add_mtf_context(df)
        assert len(result) == len(df)


class TestConfluenceAssessment:
    """Test the confluence scoring logic."""

    def test_all_bullish_strong(self):
        assert _assess_confluence("BULLISH", "BULLISH", "BULLISH") == "STRONG"

    def test_all_bearish_strong(self):
        assert _assess_confluence("BEARISH", "BEARISH", "BEARISH") == "STRONG"

    def test_two_agree_moderate(self):
        assert _assess_confluence("BULLISH", "BULLISH", "NEUTRAL") == "MODERATE"

    def test_all_neutral_weak(self):
        assert _assess_confluence("NEUTRAL", "NEUTRAL", "NEUTRAL") == "WEAK"

    def test_conflicting(self):
        assert _assess_confluence("BULLISH", "BEARISH", "NEUTRAL") == "CONFLICTING"

    def test_one_direction_weak(self):
        assert _assess_confluence("BULLISH", "NEUTRAL", "NEUTRAL") == "WEAK"
