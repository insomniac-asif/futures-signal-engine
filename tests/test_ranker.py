"""Tests for cross-instrument signal ranking."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.signals.models import Direction, SetupType, Signal
from src.signals.ranker import rank_signals, best_signal, signals_by_instrument

ET = ZoneInfo("US/Eastern")


def _sig(instrument: str, score: float, rr: float = 2.0, setup: SetupType = SetupType.ORB) -> Signal:
    return Signal(
        timestamp=datetime(2026, 3, 14, 10, 0, tzinfo=ET),
        instrument=instrument,
        setup_type=setup,
        direction=Direction.LONG,
        entry_price=5900.0,
        stop_price=5895.0,
        target_price=5910.0,
        risk_reward=rr,
        conviction_score=score,
    )


class TestRankSignals:
    """Test cross-instrument ranking."""

    def test_sorted_by_conviction(self):
        signals = [_sig("ES", 3.5), _sig("NQ", 4.2), _sig("ES", 3.8)]
        ranked = rank_signals(signals, min_conviction=3.0)
        assert ranked[0].conviction_score == 4.2
        assert ranked[1].conviction_score == 3.8
        assert ranked[2].conviction_score == 3.5

    def test_filters_below_threshold(self):
        signals = [_sig("ES", 4.0), _sig("NQ", 2.5), _sig("GC", 1.0)]
        ranked = rank_signals(signals, min_conviction=3.0)
        assert len(ranked) == 1
        assert ranked[0].instrument == "ES"

    def test_max_results(self):
        signals = [_sig("ES", 4.0 + i * 0.1) for i in range(10)]
        ranked = rank_signals(signals, min_conviction=3.0, max_results=3)
        assert len(ranked) == 3

    def test_tiebreaker_rr(self):
        s1 = _sig("ES", 4.0, rr=1.5)
        s2 = _sig("ES", 4.0, rr=2.5)
        ranked = rank_signals([s1, s2], min_conviction=3.0)
        assert ranked[0].risk_reward == 2.5

    def test_tiebreaker_instrument_priority(self):
        s1 = _sig("GC", 4.0, rr=2.0)
        s2 = _sig("ES", 4.0, rr=2.0)
        ranked = rank_signals([s1, s2], min_conviction=3.0)
        assert ranked[0].instrument == "ES"

    def test_empty_list(self):
        assert rank_signals([], min_conviction=3.0) == []

    def test_all_below_threshold(self):
        signals = [_sig("ES", 1.0), _sig("NQ", 2.0)]
        assert rank_signals(signals, min_conviction=3.0) == []


class TestBestSignal:
    """Test single best signal selection."""

    def test_returns_highest(self):
        signals = [_sig("ES", 3.5), _sig("NQ", 4.5), _sig("GC", 3.0)]
        best = best_signal(signals, min_conviction=3.0)
        assert best is not None
        assert best.conviction_score == 4.5
        assert best.instrument == "NQ"

    def test_returns_none_if_empty(self):
        assert best_signal([], min_conviction=3.0) is None

    def test_returns_none_if_all_below(self):
        signals = [_sig("ES", 2.0)]
        assert best_signal(signals, min_conviction=3.0) is None


class TestSignalsByInstrument:
    """Test grouping signals by instrument."""

    def test_groups_correctly(self):
        signals = [
            _sig("ES", 4.0), _sig("ES", 3.5),
            _sig("NQ", 4.2), _sig("GC", 3.1),
        ]
        grouped = signals_by_instrument(signals, min_conviction=3.0)
        assert len(grouped["ES"]) == 2
        assert len(grouped["NQ"]) == 1
        assert len(grouped["GC"]) == 1

    def test_sorted_within_group(self):
        signals = [_sig("ES", 3.5), _sig("ES", 4.0), _sig("ES", 3.8)]
        grouped = signals_by_instrument(signals, min_conviction=3.0)
        scores = [s.conviction_score for s in grouped["ES"]]
        assert scores == [4.0, 3.8, 3.5]

    def test_filters_below_threshold(self):
        signals = [_sig("ES", 4.0), _sig("ES", 2.0)]
        grouped = signals_by_instrument(signals, min_conviction=3.0)
        assert len(grouped["ES"]) == 1
