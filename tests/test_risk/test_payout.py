"""Tests for payout cycle tracker."""

from datetime import date

import pytest

from src.risk.payout import PayoutTracker


class TestPayoutTracker:
    """Test payout cycle tracking and eligibility."""

    @pytest.fixture
    def tracker(self) -> PayoutTracker:
        return PayoutTracker(
            min_profitable_days=5,
            first_10k_split=1.0,
            standard_split=0.90,
        )

    def test_initial_state(self, tracker):
        state = tracker.get_state()
        assert state.cycle_number == 1
        assert state.profitable_days == 0
        assert state.total_pnl == 0
        assert state.eligible is False
        assert state.days_until_eligible == 5

    def test_record_profitable_day(self, tracker):
        state = tracker.record_day(date(2026, 3, 14), pnl=200, trade_count=3)
        assert state.profitable_days == 1
        assert state.total_pnl == 200
        assert state.days_until_eligible == 4

    def test_record_red_day(self, tracker):
        state = tracker.record_day(date(2026, 3, 14), pnl=-150)
        assert state.profitable_days == 0
        assert state.total_pnl == -150
        assert state.days_until_eligible == 5

    def test_scratch_day_not_profitable(self, tracker):
        """P&L of exactly 0 is not a profitable day."""
        state = tracker.record_day(date(2026, 3, 14), pnl=0)
        assert state.profitable_days == 0

    def test_tiny_profit_counts(self, tracker):
        """Even $1 counts as a profitable day."""
        state = tracker.record_day(date(2026, 3, 14), pnl=1.0)
        assert state.profitable_days == 1

    def test_five_profitable_days_eligible(self, tracker):
        for i in range(5):
            state = tracker.record_day(date(2026, 3, 10 + i), pnl=100)

        assert state.eligible is True
        assert state.profitable_days == 5
        assert state.total_pnl == 500
        assert state.days_until_eligible == 0

    def test_not_eligible_if_net_negative(self, tracker):
        """5 profitable days but net negative overall → not eligible."""
        tracker.record_day(date(2026, 3, 10), pnl=50)
        tracker.record_day(date(2026, 3, 11), pnl=50)
        tracker.record_day(date(2026, 3, 12), pnl=50)
        tracker.record_day(date(2026, 3, 13), pnl=50)
        tracker.record_day(date(2026, 3, 14), pnl=50)
        # 5 profitable days, total +250... but add big red days
        tracker.record_day(date(2026, 3, 15), pnl=-300)
        tracker.record_day(date(2026, 3, 16), pnl=-200)

        state = tracker.get_state()
        assert state.profitable_days == 5
        assert state.total_pnl == -250
        assert state.eligible is False  # Net negative

    def test_mixed_days(self, tracker):
        """Mix of green and red days."""
        tracker.record_day(date(2026, 3, 10), pnl=200)
        tracker.record_day(date(2026, 3, 11), pnl=-100)
        tracker.record_day(date(2026, 3, 12), pnl=150)
        tracker.record_day(date(2026, 3, 13), pnl=100)
        tracker.record_day(date(2026, 3, 14), pnl=-75)
        tracker.record_day(date(2026, 3, 15), pnl=200)
        tracker.record_day(date(2026, 3, 16), pnl=125)

        state = tracker.get_state()
        assert state.profitable_days == 5  # 5 green days
        assert state.total_pnl == 600
        assert state.eligible is True

    def test_first_10k_full_split(self, tracker):
        """First $10K of payouts at 100% split."""
        # Get eligible
        for i in range(5):
            tracker.record_day(date(2026, 3, 10 + i), pnl=300)

        net = tracker.request_payout(1000)
        assert net == 1000  # 100% split

    def test_after_10k_standard_split(self, tracker):
        """After $10K total payouts, switch to 90/10."""
        # Complete first cycle
        for i in range(5):
            tracker.record_day(date(2026, 3, 10 + i), pnl=2500)
        tracker.request_payout(10000)  # Take $10K

        # New cycle
        for i in range(5):
            tracker.record_day(date(2026, 4, 10 + i), pnl=500)

        state = tracker.get_state()
        assert state.current_split == 0.90

        net = tracker.request_payout(1000)
        assert net == 900  # 90% split

    def test_payout_resets_cycle(self, tracker):
        """Taking a payout should start a new cycle."""
        for i in range(5):
            tracker.record_day(date(2026, 3, 10 + i), pnl=200)
        tracker.request_payout(500)

        state = tracker.get_state()
        assert state.cycle_number == 2
        assert state.profitable_days == 0
        assert state.total_pnl == 0

    def test_payout_not_eligible_raises(self, tracker):
        """Can't take payout without eligibility."""
        tracker.record_day(date(2026, 3, 10), pnl=200)  # Only 1 profitable day
        with pytest.raises(ValueError, match="Not eligible"):
            tracker.request_payout(200)

    def test_negative_payout_raises(self, tracker):
        for i in range(5):
            tracker.record_day(date(2026, 3, 10 + i), pnl=200)
        with pytest.raises(ValueError, match="must be positive"):
            tracker.request_payout(-100)

    def test_all_time_stats(self, tracker):
        tracker.record_day(date(2026, 3, 10), pnl=200)
        tracker.record_day(date(2026, 3, 11), pnl=-100)
        tracker.record_day(date(2026, 3, 12), pnl=150)

        stats = tracker.all_time_stats()
        assert stats["total_days"] == 3
        assert stats["profitable_days"] == 2
        assert stats["red_days"] == 1
        assert stats["day_win_rate"] == pytest.approx(2 / 3)
        assert stats["total_pnl"] == 250
        assert stats["avg_daily_pnl"] == pytest.approx(250 / 3)

    def test_daily_records_in_state(self, tracker):
        tracker.record_day(date(2026, 3, 10), pnl=200)
        tracker.record_day(date(2026, 3, 11), pnl=-50)
        state = tracker.get_state()
        assert len(state.daily_records) == 2
        assert state.daily_records[0].is_profitable is True
        assert state.daily_records[1].is_profitable is False

    def test_realistic_first_payout_cycle(self, tracker):
        """Simulate ~3 weeks to first payout at conservative pace."""
        daily_results = [
            200, -75, 150, 100, -50,       # Week 1: 3 green, 2 red, net +325
            175, 125, -100, 200, -80,       # Week 2: 3 green, 2 red, net +320
            100, 150, -60, 250, 0,          # Week 3: 3 green, 1 red, 1 scratch
        ]

        for i, pnl in enumerate(daily_results):
            tracker.record_day(date(2026, 3, 10 + i), pnl=pnl)

        state = tracker.get_state()
        # 9 profitable days, net positive
        assert state.profitable_days == 9
        assert state.total_pnl > 0
        assert state.eligible is True
        assert state.current_split == 1.0  # First $10K

    def test_multiple_payout_cycles(self, tracker):
        """Complete two full payout cycles."""
        # Cycle 1
        for i in range(5):
            tracker.record_day(date(2026, 3, 10 + i), pnl=200)
        net1 = tracker.request_payout(800)

        # Cycle 2
        for i in range(5):
            tracker.record_day(date(2026, 4, 10 + i), pnl=300)
        net2 = tracker.request_payout(1200)

        stats = tracker.all_time_stats()
        assert stats["cycles_completed"] == 2
        assert stats["total_payout"] == net1 + net2
