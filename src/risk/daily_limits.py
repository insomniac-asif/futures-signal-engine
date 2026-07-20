"""Daily risk limit enforcer — consecutive losses, daily max loss, session rules.

All checks are ADVISORY (this system doesn't auto-execute), but the dashboard
should show clear red/yellow/green status for each rule.

Rules enforced:
- Max daily loss (configurable by phase)
- Consecutive loss counter (2 losses = pause, 3 losses = done)
- Green-to-red protection (up $300+ and give back to breakeven → stop)
- Session time rules (no trading first 5 min or last 15 min of RTH)
- News event blackout
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class LimitStatus(str, Enum):
    """Traffic light status for a rule."""
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    RED = "RED"


class StopReason(str, Enum):
    """Reason for a stop-trading advisory."""
    MAX_DAILY_LOSS = "MAX_DAILY_LOSS"
    CONSECUTIVE_LOSSES = "CONSECUTIVE_LOSSES"
    THREE_LOSS_DONE = "THREE_LOSS_DONE"
    GREEN_TO_RED = "GREEN_TO_RED"
    SESSION_RESTRICTED = "SESSION_RESTRICTED"
    NEWS_BLACKOUT = "NEWS_BLACKOUT"
    PAUSE_ACTIVE = "PAUSE_ACTIVE"


@dataclass
class TradeResult:
    """Record of a completed trade's P&L."""
    timestamp: datetime
    pnl: float
    instrument: str = ""
    setup_type: str = ""


@dataclass
class RuleCheck:
    """Result of checking a single rule."""
    rule_name: str
    status: LimitStatus
    message: str
    stop_reason: StopReason | None = None


@dataclass
class DailyLimitState:
    """Complete daily limit state snapshot."""
    daily_pnl: float
    max_daily_loss: float
    trade_count: int
    win_count: int
    loss_count: int
    consecutive_losses: int
    peak_pnl: float
    rules: list[RuleCheck]
    should_stop: bool
    stop_reasons: list[StopReason]

    @property
    def win_rate(self) -> float:
        """Today's win rate."""
        if self.trade_count == 0:
            return 0.0
        return self.win_count / self.trade_count


class DailyLimits:
    """Enforces intraday risk rules.

    Usage:
        limits = DailyLimits(
            max_daily_loss=500,
            consecutive_loss_pause=2,
            max_daily_losses=3,
            green_to_red_threshold=300,
            no_trade_open_minutes=5,
            no_trade_close_minutes=15,
        )

        # After each trade:
        limits.record_trade(TradeResult(timestamp=now, pnl=-150))
        state = limits.check_all(current_time=now)
        if state.should_stop:
            print("STOP TRADING:", state.stop_reasons)
    """

    def __init__(
        self,
        max_daily_loss: float,
        consecutive_loss_pause: int = 2,
        max_daily_losses: int = 3,
        green_to_red_threshold: float = 300.0,
        no_trade_open_minutes: int = 5,
        no_trade_close_minutes: int = 15,
        news_blackout_minutes: int = 5,
        rth_start: str = "09:30",
        rth_end: str = "16:00",
    ) -> None:
        """Initialize daily limits.

        Args:
            max_daily_loss: Maximum daily dollar loss before stopping.
            consecutive_loss_pause: Pause after this many consecutive losses.
            max_daily_losses: Done for day after this many total losses.
            green_to_red_threshold: If up this much and return to breakeven, stop.
            no_trade_open_minutes: Don't trade first N minutes of RTH.
            no_trade_close_minutes: Don't trade last N minutes before RTH close.
            news_blackout_minutes: No trading N minutes before/after major events.
            rth_start: RTH start time (HH:MM).
            rth_end: RTH end time (HH:MM).
        """
        self._max_daily_loss = max_daily_loss
        self._consecutive_loss_pause = consecutive_loss_pause
        self._max_daily_losses = max_daily_losses
        self._green_to_red_threshold = green_to_red_threshold
        self._no_trade_open_minutes = no_trade_open_minutes
        self._no_trade_close_minutes = no_trade_close_minutes
        self._news_blackout_minutes = news_blackout_minutes
        self._rth_start = time(*[int(x) for x in rth_start.split(":")])
        self._rth_end = time(*[int(x) for x in rth_end.split(":")])

        # State
        self._trades: list[TradeResult] = []
        self._daily_pnl: float = 0.0
        self._peak_pnl: float = 0.0
        self._consecutive_losses: int = 0
        self._total_losses: int = 0
        self._total_wins: int = 0
        self._pause_until: datetime | None = None
        self._news_events: list[datetime] = []

    def record_trade(self, trade: TradeResult) -> DailyLimitState:
        """Record a completed trade and update all counters.

        Args:
            trade: Completed trade result.

        Returns:
            Updated DailyLimitState after recording.
        """
        self._trades.append(trade)
        self._daily_pnl += trade.pnl

        if trade.pnl > 0:
            self._total_wins += 1
            self._consecutive_losses = 0
        elif trade.pnl < 0:
            self._total_losses += 1
            self._consecutive_losses += 1
        # Scratch (pnl == 0) doesn't reset consecutive losses

        # Track peak P&L for green-to-red
        if self._daily_pnl > self._peak_pnl:
            self._peak_pnl = self._daily_pnl

        # Set pause after consecutive losses
        if self._consecutive_losses >= self._consecutive_loss_pause:
            self._pause_until = trade.timestamp + timedelta(minutes=30)
            logger.warning(
                "%d consecutive losses — pausing until %s",
                self._consecutive_losses, self._pause_until,
            )

        return self.check_all(trade.timestamp)

    def set_news_events(self, events: list[datetime]) -> None:
        """Set today's news event times for blackout checking.

        Args:
            events: List of event timestamps (tz-aware).
        """
        self._news_events = sorted(events)

    def check_all(self, current_time: datetime) -> DailyLimitState:
        """Run all rule checks and return comprehensive state.

        Args:
            current_time: Current timestamp (tz-aware).

        Returns:
            DailyLimitState with all rule check results.
        """
        rules: list[RuleCheck] = []
        stop_reasons: list[StopReason] = []

        # 1. Max daily loss
        loss_check = self._check_daily_loss()
        rules.append(loss_check)
        if loss_check.stop_reason:
            stop_reasons.append(loss_check.stop_reason)

        # 2. Consecutive losses
        consec_check = self._check_consecutive_losses()
        rules.append(consec_check)
        if consec_check.stop_reason:
            stop_reasons.append(consec_check.stop_reason)

        # 3. Total losses (3-loss rule)
        total_check = self._check_total_losses()
        rules.append(total_check)
        if total_check.stop_reason:
            stop_reasons.append(total_check.stop_reason)

        # 4. Green-to-red protection
        gtr_check = self._check_green_to_red()
        rules.append(gtr_check)
        if gtr_check.stop_reason:
            stop_reasons.append(gtr_check.stop_reason)

        # 5. Session time rules
        session_check = self._check_session_time(current_time)
        rules.append(session_check)
        if session_check.stop_reason:
            stop_reasons.append(session_check.stop_reason)

        # 6. Pause timer
        pause_check = self._check_pause(current_time)
        rules.append(pause_check)
        if pause_check.stop_reason:
            stop_reasons.append(pause_check.stop_reason)

        # 7. News blackout
        news_check = self._check_news_blackout(current_time)
        rules.append(news_check)
        if news_check.stop_reason:
            stop_reasons.append(news_check.stop_reason)

        return DailyLimitState(
            daily_pnl=self._daily_pnl,
            max_daily_loss=self._max_daily_loss,
            trade_count=len(self._trades),
            win_count=self._total_wins,
            loss_count=self._total_losses,
            consecutive_losses=self._consecutive_losses,
            peak_pnl=self._peak_pnl,
            rules=rules,
            should_stop=len(stop_reasons) > 0,
            stop_reasons=stop_reasons,
        )

    def reset(self) -> None:
        """Reset all counters for a new trading day."""
        self._trades = []
        self._daily_pnl = 0.0
        self._peak_pnl = 0.0
        self._consecutive_losses = 0
        self._total_losses = 0
        self._total_wins = 0
        self._pause_until = None
        self._news_events = []

    def _check_daily_loss(self) -> RuleCheck:
        """Check if daily loss limit has been reached."""
        if self._daily_pnl <= -self._max_daily_loss:
            return RuleCheck(
                rule_name="Max Daily Loss",
                status=LimitStatus.RED,
                message=f"Daily loss limit hit: ${self._daily_pnl:.0f} (limit: -${self._max_daily_loss:.0f})",
                stop_reason=StopReason.MAX_DAILY_LOSS,
            )

        remaining = self._max_daily_loss + self._daily_pnl
        pct_used = 1.0 - (remaining / self._max_daily_loss) if self._max_daily_loss > 0 else 0

        if pct_used > 0.75:
            return RuleCheck(
                rule_name="Max Daily Loss",
                status=LimitStatus.YELLOW,
                message=f"${remaining:.0f} of daily loss budget remaining",
            )

        return RuleCheck(
            rule_name="Max Daily Loss",
            status=LimitStatus.GREEN,
            message=f"${remaining:.0f} of daily loss budget remaining",
        )

    def _check_consecutive_losses(self) -> RuleCheck:
        """Check consecutive loss counter."""
        if self._consecutive_losses >= self._max_daily_losses:
            return RuleCheck(
                rule_name="Consecutive Losses",
                status=LimitStatus.RED,
                message=f"{self._consecutive_losses} consecutive losses — done for the day",
                stop_reason=StopReason.CONSECUTIVE_LOSSES,
            )

        if self._consecutive_losses >= self._consecutive_loss_pause:
            return RuleCheck(
                rule_name="Consecutive Losses",
                status=LimitStatus.YELLOW,
                message=f"{self._consecutive_losses} consecutive losses — take a 30 min pause",
            )

        return RuleCheck(
            rule_name="Consecutive Losses",
            status=LimitStatus.GREEN,
            message=f"{self._consecutive_losses} consecutive losses",
        )

    def _check_total_losses(self) -> RuleCheck:
        """Check total loss count for the day."""
        if self._total_losses >= self._max_daily_losses:
            return RuleCheck(
                rule_name="Total Losses",
                status=LimitStatus.RED,
                message=f"{self._total_losses} losses today — done for the day",
                stop_reason=StopReason.THREE_LOSS_DONE,
            )

        if self._total_losses == self._max_daily_losses - 1:
            return RuleCheck(
                rule_name="Total Losses",
                status=LimitStatus.YELLOW,
                message=f"{self._total_losses}/{self._max_daily_losses} losses — one more and done",
            )

        return RuleCheck(
            rule_name="Total Losses",
            status=LimitStatus.GREEN,
            message=f"{self._total_losses}/{self._max_daily_losses} losses",
        )

    def _check_green_to_red(self) -> RuleCheck:
        """Check green-to-red protection."""
        if (
            self._peak_pnl >= self._green_to_red_threshold
            and self._daily_pnl <= 0
        ):
            return RuleCheck(
                rule_name="Green-to-Red",
                status=LimitStatus.RED,
                message=(
                    f"Was up ${self._peak_pnl:.0f}, now at ${self._daily_pnl:.0f} — "
                    f"green-to-red protection triggered"
                ),
                stop_reason=StopReason.GREEN_TO_RED,
            )

        if (
            self._peak_pnl >= self._green_to_red_threshold
            and self._daily_pnl < self._peak_pnl * 0.5
        ):
            return RuleCheck(
                rule_name="Green-to-Red",
                status=LimitStatus.YELLOW,
                message=(
                    f"Peak P&L: ${self._peak_pnl:.0f}, current: ${self._daily_pnl:.0f} — "
                    f"giving back gains"
                ),
            )

        return RuleCheck(
            rule_name="Green-to-Red",
            status=LimitStatus.GREEN,
            message=f"P&L: ${self._daily_pnl:.0f} (peak: ${self._peak_pnl:.0f})",
        )

    def _check_session_time(self, current_time: datetime) -> RuleCheck:
        """Check session time restrictions."""
        t = current_time.time() if isinstance(current_time, datetime) else current_time

        # No trade zone: first N minutes of RTH
        open_h, open_m = self._rth_start.hour, self._rth_start.minute
        no_trade_end = time(
            open_h + (open_m + self._no_trade_open_minutes) // 60,
            (open_m + self._no_trade_open_minutes) % 60,
        )
        if self._rth_start <= t < no_trade_end:
            return RuleCheck(
                rule_name="Session Time",
                status=LimitStatus.RED,
                message=f"No trading first {self._no_trade_open_minutes} min of RTH",
                stop_reason=StopReason.SESSION_RESTRICTED,
            )

        # No trade zone: last N minutes before close
        close_h, close_m = self._rth_end.hour, self._rth_end.minute
        total_minutes = close_h * 60 + close_m - self._no_trade_close_minutes
        no_trade_start = time(total_minutes // 60, total_minutes % 60)
        if no_trade_start <= t <= self._rth_end:
            return RuleCheck(
                rule_name="Session Time",
                status=LimitStatus.RED,
                message=f"No trading last {self._no_trade_close_minutes} min before close",
                stop_reason=StopReason.SESSION_RESTRICTED,
            )

        return RuleCheck(
            rule_name="Session Time",
            status=LimitStatus.GREEN,
            message="Within trading window",
        )

    def _check_pause(self, current_time: datetime) -> RuleCheck:
        """Check if a pause timer is active."""
        if self._pause_until and current_time < self._pause_until:
            remaining = (self._pause_until - current_time).total_seconds() / 60
            return RuleCheck(
                rule_name="Pause Timer",
                status=LimitStatus.YELLOW,
                message=f"Paused for {remaining:.0f} more minutes after consecutive losses",
                stop_reason=StopReason.PAUSE_ACTIVE,
            )

        return RuleCheck(
            rule_name="Pause Timer",
            status=LimitStatus.GREEN,
            message="No pause active",
        )

    def _check_news_blackout(self, current_time: datetime) -> RuleCheck:
        """Check if currently in a news blackout window."""
        blackout_delta = timedelta(minutes=self._news_blackout_minutes)

        for event_time in self._news_events:
            window_start = event_time - blackout_delta
            window_end = event_time + blackout_delta
            if window_start <= current_time <= window_end:
                return RuleCheck(
                    rule_name="News Blackout",
                    status=LimitStatus.RED,
                    message=f"News event blackout (event at {event_time.strftime('%H:%M')})",
                    stop_reason=StopReason.NEWS_BLACKOUT,
                )

        return RuleCheck(
            rule_name="News Blackout",
            status=LimitStatus.GREEN,
            message="No upcoming events in blackout window",
        )
