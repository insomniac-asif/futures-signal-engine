"""Tests for signal scoring model with 6 dimensions."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.config import ScoringWeights
from src.signals.models import Direction, SetupType, Signal
from src.signals.scorer import score_signal, apply_scores, filter_by_conviction

ET = ZoneInfo("US/Eastern")


@pytest.fixture
def weights() -> ScoringWeights:
    return ScoringWeights(
        pattern_quality=0.20,
        level_confluence=0.20,
        volume_confirmation=0.15,
        context_alignment=0.20,
        risk_reward=0.10,
        mtf_confluence=0.15,
    )


def _make_signal(breakdown: dict[str, float] | None = None) -> Signal:
    """Create a signal with optional score breakdown."""
    return Signal(
        timestamp=datetime(2026, 3, 14, 10, 0, tzinfo=ET),
        instrument="ES",
        setup_type=SetupType.ORB,
        direction=Direction.LONG,
        entry_price=5910.0,
        stop_price=5905.0,
        target_price=5920.0,
        risk_reward=2.0,
        score_breakdown=breakdown or {},
    )


class TestScoring:
    """Test conviction score calculation."""

    def test_perfect_score(self, weights):
        """All 6 dimensions at 1.0 should give 5.0."""
        sig = _make_signal({
            "pattern_quality": 1.0,
            "level_confluence": 1.0,
            "volume_confirmation": 1.0,
            "context_alignment": 1.0,
            "risk_reward": 1.0,
            "mtf_confluence": 1.0,
        })
        score = score_signal(sig, weights)
        assert score == pytest.approx(5.0)

    def test_zero_score(self, weights):
        """All dimensions at 0.0 should give 0.0."""
        sig = _make_signal({
            "pattern_quality": 0.0,
            "level_confluence": 0.0,
            "volume_confirmation": 0.0,
            "context_alignment": 0.0,
            "risk_reward": 0.0,
            "mtf_confluence": 0.0,
        })
        score = score_signal(sig, weights)
        assert score == pytest.approx(0.0)

    def test_half_score(self, weights):
        """All dimensions at 0.5 should give 2.5."""
        sig = _make_signal({
            "pattern_quality": 0.5,
            "level_confluence": 0.5,
            "volume_confirmation": 0.5,
            "context_alignment": 0.5,
            "risk_reward": 0.5,
            "mtf_confluence": 0.5,
        })
        score = score_signal(sig, weights)
        assert score == pytest.approx(2.5)

    def test_weighted_correctly(self, weights):
        """Score should reflect weights."""
        sig = _make_signal({
            "pattern_quality": 1.0,
            "level_confluence": 1.0,
            "volume_confirmation": 0.0,
            "context_alignment": 0.0,
            "risk_reward": 0.0,
            "mtf_confluence": 0.0,
        })
        score = score_signal(sig, weights)
        # Should be (0.20 + 0.20) * 5 = 2.0
        assert score == pytest.approx(2.0)

    def test_mtf_dimension_contributes(self, weights):
        """MTF dimension should add to the score."""
        sig_no_mtf = _make_signal({
            "pattern_quality": 0.5, "level_confluence": 0.5,
            "volume_confirmation": 0.5, "context_alignment": 0.5,
            "risk_reward": 0.5, "mtf_confluence": 0.0,
        })
        sig_with_mtf = _make_signal({
            "pattern_quality": 0.5, "level_confluence": 0.5,
            "volume_confirmation": 0.5, "context_alignment": 0.5,
            "risk_reward": 0.5, "mtf_confluence": 1.0,
        })
        score_no = score_signal(sig_no_mtf, weights)
        score_with = score_signal(sig_with_mtf, weights)
        assert score_with > score_no
        assert score_with - score_no == pytest.approx(0.15 * 5)

    def test_clamping(self, weights):
        """Scores above 1.0 or below 0.0 should be clamped."""
        sig = _make_signal({
            "pattern_quality": 1.5,
            "level_confluence": -0.2,
            "volume_confirmation": 0.5,
            "context_alignment": 0.5,
            "risk_reward": 0.5,
            "mtf_confluence": 0.5,
        })
        score = score_signal(sig, weights)
        expected = (1.0 * 0.20 + 0.0 * 0.20 + 0.5 * 0.15 + 0.5 * 0.20 + 0.5 * 0.10 + 0.5 * 0.15) * 5
        assert score == pytest.approx(expected)

    def test_empty_breakdown(self, weights):
        sig = _make_signal({})
        score = score_signal(sig, weights)
        assert score == 0.0

    def test_missing_dimensions_treated_as_zero(self, weights):
        sig = _make_signal({"pattern_quality": 1.0})
        score = score_signal(sig, weights)
        assert score == pytest.approx(1.0 * 0.20 * 5)

    def test_backward_compatible_5_dimensions(self, weights):
        """Old 5-dimension breakdowns should still work (mtf defaults to 0)."""
        sig = _make_signal({
            "pattern_quality": 0.8, "level_confluence": 0.6,
            "volume_confirmation": 0.7, "context_alignment": 0.5,
            "risk_reward": 0.4,
        })
        score = score_signal(sig, weights)
        assert score > 0


class TestApplyScores:
    """Test batch scoring."""

    def test_apply_scores_sets_conviction(self, weights):
        signals = [
            _make_signal({"pattern_quality": 0.8, "level_confluence": 0.6,
                          "volume_confirmation": 0.7, "context_alignment": 0.5,
                          "risk_reward": 0.4, "mtf_confluence": 0.8}),
            _make_signal({"pattern_quality": 0.3, "level_confluence": 0.2,
                          "volume_confirmation": 0.1, "context_alignment": 0.1,
                          "risk_reward": 0.1, "mtf_confluence": 0.1}),
        ]
        scored = apply_scores(signals, weights)
        assert scored[0].conviction_score > scored[1].conviction_score
        assert scored[0].conviction_score > 0

    def test_empty_list(self, weights):
        assert apply_scores([], weights) == []


class TestFilterByConviction:
    """Test conviction threshold filtering."""

    def test_filter_removes_low_scores(self, weights):
        signals = [
            _make_signal({"pattern_quality": 1.0, "level_confluence": 1.0,
                          "volume_confirmation": 1.0, "context_alignment": 1.0,
                          "risk_reward": 1.0, "mtf_confluence": 1.0}),
            _make_signal({"pattern_quality": 0.1, "level_confluence": 0.1,
                          "volume_confirmation": 0.1, "context_alignment": 0.1,
                          "risk_reward": 0.1, "mtf_confluence": 0.1}),
        ]
        scored = apply_scores(signals, weights)
        filtered = filter_by_conviction(scored, min_conviction=3.0)
        assert len(filtered) == 1
        assert filtered[0].conviction_score >= 3.0

    def test_filter_keeps_exact_threshold(self, weights):
        sig = _make_signal({
            "pattern_quality": 0.6, "level_confluence": 0.6,
            "volume_confirmation": 0.6, "context_alignment": 0.6,
            "risk_reward": 0.6, "mtf_confluence": 0.6,
        })
        sig.conviction_score = 3.0
        filtered = filter_by_conviction([sig], min_conviction=3.0)
        assert len(filtered) == 1

    def test_filter_all_below(self, weights):
        sig = _make_signal({"pattern_quality": 0.1})
        sig.conviction_score = 0.5
        filtered = filter_by_conviction([sig], min_conviction=3.0)
        assert len(filtered) == 0
