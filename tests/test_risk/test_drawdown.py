"""Tests for EOD drawdown tracker."""

from datetime import date

import pytest

from src.risk.drawdown import DrawdownStatus, DrawdownTracker


class TestDrawdownTracker:
    """Test core drawdown tracking logic."""

    def test_initial_state(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        state = tracker.get_state()
        assert state.equity == 50000
        assert state.high_water_mark == 50000
        assert state.drawdown_floor == 47500
        assert state.cushion == 2500
        assert state.cushion_pct == pytest.approx(1.0)
        assert state.status == DrawdownStatus.SAFE

    def test_profit_day_trails_floor_up(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        tracker.update_eod(date(2026, 3, 14), eod_equity=50500)

        state = tracker.get_state()
        assert state.equity == 50500
        assert state.high_water_mark == 50500
        assert state.drawdown_floor == 48000  # 50500 - 2500
        assert state.cushion == 2500  # Always 2500 at new high

    def test_loss_day_floor_stays(self):
        """Floor never moves down."""
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        tracker.update_eod(date(2026, 3, 14), eod_equity=50500)
        tracker.update_eod(date(2026, 3, 15), eod_equity=50200)

        state = tracker.get_state()
        assert state.equity == 50200
        assert state.high_water_mark == 50500  # Still the old high
        assert state.drawdown_floor == 48000   # Still based on old high
        assert state.cushion == 2200           # 50200 - 48000

    def test_multiple_new_highs(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        tracker.update_eod(date(2026, 3, 14), eod_equity=50300)
        tracker.update_eod(date(2026, 3, 15), eod_equity=50800)
        tracker.update_eod(date(2026, 3, 16), eod_equity=51200)

        state = tracker.get_state()
        assert state.high_water_mark == 51200
        assert state.drawdown_floor == 48700  # 51200 - 2500

    def test_breach(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        state = tracker.update_eod(date(2026, 3, 14), eod_equity=47500)

        assert state.status == DrawdownStatus.BREACHED
        assert state.cushion == 0

    def test_below_breach(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        state = tracker.update_eod(date(2026, 3, 14), eod_equity=47000)

        assert state.status == DrawdownStatus.BREACHED
        assert state.cushion == -500

    def test_danger_zone(self):
        """Cushion < 30% of max drawdown = DANGER."""
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        # Need cushion < 750 (30% of 2500). Equity = 47500 + 700 = 48200
        state = tracker.update_eod(date(2026, 3, 14), eod_equity=48200)

        assert state.cushion == 700
        assert state.cushion_pct == pytest.approx(0.28)
        assert state.status == DrawdownStatus.DANGER

    def test_warning_zone(self):
        """Cushion 30-50% = WARNING."""
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        # Need cushion between 750 and 1250. Equity = 47500 + 1000 = 48500
        state = tracker.update_eod(date(2026, 3, 14), eod_equity=48500)

        assert state.cushion == 1000
        assert state.cushion_pct == pytest.approx(0.4)
        assert state.status == DrawdownStatus.WARNING

    def test_caution_zone(self):
        """Cushion 50-75% = CAUTION."""
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        # Need cushion between 1250 and 1875. Equity = 47500 + 1500 = 49000
        state = tracker.update_eod(date(2026, 3, 14), eod_equity=49000)

        assert state.cushion == 1500
        assert state.cushion_pct == pytest.approx(0.6)
        assert state.status == DrawdownStatus.CAUTION

    def test_safe_zone(self):
        """Cushion > 75% = SAFE."""
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        state = tracker.update_eod(date(2026, 3, 14), eod_equity=50100)

        assert state.status == DrawdownStatus.SAFE

    def test_history_tracking(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        tracker.update_eod(date(2026, 3, 14), eod_equity=50300)
        tracker.update_eod(date(2026, 3, 15), eod_equity=50100)
        tracker.update_eod(date(2026, 3, 16), eod_equity=50500)

        history = tracker.history
        assert len(history) == 3
        assert history[0].date == date(2026, 3, 14)
        assert history[0].daily_pnl == 300
        assert history[1].daily_pnl == -200
        assert history[2].daily_pnl == 400

    def test_would_breach(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        assert not tracker.would_breach(2000)
        assert tracker.would_breach(2500)
        assert tracker.would_breach(3000)

    def test_max_loss_before_breach(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        assert tracker.max_loss_before_breach() == 2500

        tracker.update_eod(date(2026, 3, 14), eod_equity=49000)
        assert tracker.max_loss_before_breach() == 1500  # 49000 - 47500

    def test_check_intraday(self):
        """Intraday check should NOT update high water mark or floor."""
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)

        # Intraday equity spike
        state = tracker.check_intraday(current_equity=51000)
        assert state.equity == 51000
        assert state.cushion == 3500

        # But tracker state unchanged
        assert tracker.high_water_mark == 50000
        assert tracker.drawdown_floor == 47500

    def test_check_intraday_danger(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        # Cushion = 48000 - 47500 = 500, pct = 500/2500 = 0.20 → DANGER (<30%)
        state = tracker.check_intraday(current_equity=48000)
        assert state.status == DrawdownStatus.DANGER

    def test_days_tracked(self):
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)
        assert tracker.get_state().days_tracked == 0
        tracker.update_eod(date(2026, 3, 14), eod_equity=50100)
        assert tracker.get_state().days_tracked == 1

    def test_realistic_scenario(self):
        """Simulate a realistic 5-day trading week."""
        tracker = DrawdownTracker(starting_equity=50000, max_drawdown=2500)

        # Monday: +$200
        tracker.update_eod(date(2026, 3, 9), eod_equity=50200)
        assert tracker.drawdown_floor == 47700  # Trailed up

        # Tuesday: +$150
        tracker.update_eod(date(2026, 3, 10), eod_equity=50350)
        assert tracker.drawdown_floor == 47850

        # Wednesday: -$300
        tracker.update_eod(date(2026, 3, 11), eod_equity=50050)
        assert tracker.drawdown_floor == 47850  # Floor didn't move

        # Thursday: -$400
        tracker.update_eod(date(2026, 3, 12), eod_equity=49650)
        assert tracker.drawdown_floor == 47850
        assert tracker.cushion == 1800

        # Friday: +$100
        tracker.update_eod(date(2026, 3, 13), eod_equity=49750)
        assert tracker.drawdown_floor == 47850  # Still no new high
        state = tracker.get_state()
        assert state.days_tracked == 5
        # Cushion = 49750 - 47850 = 1900, pct = 1900/2500 = 0.76 → SAFE (>75%)
        assert state.status == DrawdownStatus.SAFE
