"""Tests for daily risk limit enforcer."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.risk.daily_limits import (
    DailyLimits,
    LimitStatus,
    StopReason,
    TradeResult,
)

ET = ZoneInfo("US/Eastern")


@pytest.fixture
def limits() -> DailyLimits:
    return DailyLimits(
        max_daily_loss=500,
        consecutive_loss_pause=2,
        max_daily_losses=3,
        green_to_red_threshold=300,
        no_trade_open_minutes=5,
        no_trade_close_minutes=15,
        news_blackout_minutes=5,
    )


def _time(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 3, 14, hour, minute, tzinfo=ET)


class TestMaxDailyLoss:
    """Test daily loss limit enforcement."""

    def test_under_limit_green(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        state = limits.check_all(_time(10, 5))
        loss_rule = next(r for r in state.rules if r.rule_name == "Max Daily Loss")
        assert loss_rule.status == LimitStatus.GREEN

    def test_approaching_limit_yellow(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-400))
        state = limits.check_all(_time(10, 5))
        loss_rule = next(r for r in state.rules if r.rule_name == "Max Daily Loss")
        assert loss_rule.status == LimitStatus.YELLOW

    def test_at_limit_red(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-500))
        state = limits.check_all(_time(10, 5))
        loss_rule = next(r for r in state.rules if r.rule_name == "Max Daily Loss")
        assert loss_rule.status == LimitStatus.RED
        assert state.should_stop is True
        assert StopReason.MAX_DAILY_LOSS in state.stop_reasons

    def test_beyond_limit(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-600))
        state = limits.check_all(_time(10, 5))
        assert state.should_stop is True


class TestConsecutiveLosses:
    """Test consecutive loss counter and pause."""

    def test_first_loss_green(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        state = limits.check_all(_time(10, 5))
        assert state.consecutive_losses == 1
        consec_rule = next(r for r in state.rules if r.rule_name == "Consecutive Losses")
        assert consec_rule.status == LimitStatus.GREEN

    def test_two_losses_yellow_pause(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        state = limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-100))
        assert state.consecutive_losses == 2
        consec_rule = next(r for r in state.rules if r.rule_name == "Consecutive Losses")
        assert consec_rule.status == LimitStatus.YELLOW

    def test_three_losses_red_done(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-100))
        state = limits.record_trade(TradeResult(timestamp=_time(10, 20), pnl=-100))
        assert state.consecutive_losses == 3
        assert state.should_stop is True
        assert StopReason.CONSECUTIVE_LOSSES in state.stop_reasons

    def test_win_resets_consecutive(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=200))
        state = limits.check_all(_time(10, 15))
        assert state.consecutive_losses == 0

    def test_scratch_doesnt_reset(self, limits):
        """A scratch (pnl=0) should NOT reset consecutive losses."""
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=0))
        state = limits.check_all(_time(10, 15))
        assert state.consecutive_losses == 1


class TestTotalLosses:
    """Test 3-loss-done rule."""

    def test_three_nonconsecutive_losses_stops(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-50))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=100))
        limits.record_trade(TradeResult(timestamp=_time(10, 20), pnl=-50))
        limits.record_trade(TradeResult(timestamp=_time(10, 30), pnl=100))
        state = limits.record_trade(TradeResult(timestamp=_time(10, 40), pnl=-50))
        assert state.loss_count == 3
        assert state.should_stop is True
        assert StopReason.THREE_LOSS_DONE in state.stop_reasons

    def test_two_losses_warning(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-50))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=100))
        state = limits.record_trade(TradeResult(timestamp=_time(10, 20), pnl=-50))
        total_rule = next(r for r in state.rules if r.rule_name == "Total Losses")
        assert total_rule.status == LimitStatus.YELLOW


class TestGreenToRed:
    """Test green-to-red protection."""

    def test_no_trigger_when_below_threshold(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=200))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-200))
        state = limits.check_all(_time(10, 15))
        gtr = next(r for r in state.rules if r.rule_name == "Green-to-Red")
        assert gtr.status == LimitStatus.GREEN  # Peak was 200, below 300 threshold

    def test_trigger_when_above_threshold_and_back(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=400))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-400))
        state = limits.check_all(_time(10, 15))
        gtr = next(r for r in state.rules if r.rule_name == "Green-to-Red")
        assert gtr.status == LimitStatus.RED
        assert StopReason.GREEN_TO_RED in state.stop_reasons

    def test_yellow_when_giving_back(self, limits):
        """Giving back more than half of peak gains → yellow."""
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=400))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-250))
        state = limits.check_all(_time(10, 15))
        gtr = next(r for r in state.rules if r.rule_name == "Green-to-Red")
        assert gtr.status == LimitStatus.YELLOW

    def test_still_profitable_no_trigger(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=500))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-200))
        state = limits.check_all(_time(10, 15))
        # Still up $300, gave back some but not to breakeven
        gtr = next(r for r in state.rules if r.rule_name == "Green-to-Red")
        assert gtr.stop_reason is None


class TestSessionTime:
    """Test session time restrictions."""

    def test_first_5_minutes_restricted(self, limits):
        state = limits.check_all(_time(9, 32))
        session = next(r for r in state.rules if r.rule_name == "Session Time")
        assert session.status == LimitStatus.RED
        assert StopReason.SESSION_RESTRICTED in state.stop_reasons

    def test_after_open_ok(self, limits):
        state = limits.check_all(_time(9, 36))
        session = next(r for r in state.rules if r.rule_name == "Session Time")
        assert session.status == LimitStatus.GREEN

    def test_last_15_minutes_restricted(self, limits):
        state = limits.check_all(_time(15, 50))
        session = next(r for r in state.rules if r.rule_name == "Session Time")
        assert session.status == LimitStatus.RED

    def test_mid_session_ok(self, limits):
        state = limits.check_all(_time(11, 0))
        session = next(r for r in state.rules if r.rule_name == "Session Time")
        assert session.status == LimitStatus.GREEN


class TestPauseTimer:
    """Test pause timer after consecutive losses."""

    def test_pause_active_after_consecutive_losses(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-100))

        # Check 15 minutes later — should still be paused (30 min pause)
        state = limits.check_all(_time(10, 25))
        pause = next(r for r in state.rules if r.rule_name == "Pause Timer")
        assert pause.status == LimitStatus.YELLOW
        assert StopReason.PAUSE_ACTIVE in state.stop_reasons

    def test_pause_expired(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-100))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-100))

        # Check 40 minutes after last loss — pause should be over
        state = limits.check_all(_time(10, 50))
        pause = next(r for r in state.rules if r.rule_name == "Pause Timer")
        assert pause.status == LimitStatus.GREEN


class TestNewsBlackout:
    """Test news event blackout windows."""

    def test_during_blackout(self, limits):
        fomc_time = _time(14, 0)
        limits.set_news_events([fomc_time])
        state = limits.check_all(_time(13, 57))
        news = next(r for r in state.rules if r.rule_name == "News Blackout")
        assert news.status == LimitStatus.RED
        assert StopReason.NEWS_BLACKOUT in state.stop_reasons

    def test_after_blackout(self, limits):
        fomc_time = _time(14, 0)
        limits.set_news_events([fomc_time])
        state = limits.check_all(_time(14, 10))
        news = next(r for r in state.rules if r.rule_name == "News Blackout")
        assert news.status == LimitStatus.GREEN

    def test_no_events(self, limits):
        state = limits.check_all(_time(10, 0))
        news = next(r for r in state.rules if r.rule_name == "News Blackout")
        assert news.status == LimitStatus.GREEN


class TestDailyLimitsIntegration:
    """Integration tests for the full daily limits system."""

    def test_reset_clears_everything(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-200))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-200))
        limits.reset()
        state = limits.check_all(_time(10, 30))
        assert state.daily_pnl == 0
        assert state.trade_count == 0
        assert state.consecutive_losses == 0
        assert not state.should_stop

    def test_win_rate_tracking(self, limits):
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=200))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-100))
        limits.record_trade(TradeResult(timestamp=_time(10, 20), pnl=150))
        state = limits.check_all(_time(10, 25))
        assert state.win_rate == pytest.approx(2 / 3)

    def test_multiple_stop_reasons(self, limits):
        """Can have multiple stop reasons simultaneously."""
        limits.record_trade(TradeResult(timestamp=_time(10), pnl=-200))
        limits.record_trade(TradeResult(timestamp=_time(10, 5), pnl=-200))
        limits.record_trade(TradeResult(timestamp=_time(10, 10), pnl=-200))
        # Now: -$600 (> daily limit), 3 consecutive losses, 3 total losses
        state = limits.check_all(_time(10, 15))
        assert len(state.stop_reasons) >= 2
        assert StopReason.MAX_DAILY_LOSS in state.stop_reasons
        assert StopReason.THREE_LOSS_DONE in state.stop_reasons

    def test_realistic_good_day(self, limits):
        """Simulate a good trading day — 'one and done'."""
        limits.record_trade(TradeResult(timestamp=_time(9, 45), pnl=250))
        state = limits.check_all(_time(9, 50))
        assert state.daily_pnl == 250
        assert not state.should_stop
        assert state.win_count == 1
        assert state.loss_count == 0

    def test_realistic_bad_day(self, limits):
        """Simulate hitting the 3-loss rule."""
        limits.record_trade(TradeResult(timestamp=_time(9, 45), pnl=-120))
        limits.record_trade(TradeResult(timestamp=_time(10, 30), pnl=-130))
        state = limits.record_trade(TradeResult(timestamp=_time(11, 0), pnl=-110))
        assert state.should_stop is True
        assert state.daily_pnl == -360
