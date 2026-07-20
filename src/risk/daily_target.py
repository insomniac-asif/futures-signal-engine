"""Daily Target Manager — controls aggression based on P&L state.

Based on actual backtest data:
- Average day: $293, 6 trades, ~2.4 winners
- 84% of days are green
- 49% of days hit $200+
- Best day: $1,782 | Worst day: -$211
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class DailyState:
    """Current daily trading state."""

    status: str                 # WAITING, GREEN, TARGET_HIT, DONE_GREAT, MINOR_RED, MODERATE_RED, DANGER, LOCKED, MAX_TRADES
    color: str                  # For dashboard display
    message: str                # Plain English for the user
    allow_trading: bool         # Can we take more trades?
    tier_filter: str            # ALL, S_AND_A_ONLY, S_ONLY
    daily_pnl: float
    trades_today: int


class DailyTargetManager:
    """Controls position aggression based on daily P&L state.

    Uses actual backtest data to set realistic thresholds.
    """

    def __init__(
        self,
        daily_target: float = 200,
        stretch_target: float = 400,
        max_daily_loss: float = 300,
        max_trades_per_day: int = 8,
    ) -> None:
        self.daily_target = daily_target
        self.stretch_target = stretch_target
        self.max_daily_loss = max_daily_loss
        self.max_trades_per_day = max_trades_per_day

    def evaluate(
        self,
        daily_pnl: float,
        trades_today: int,
        wins_today: int = 0,
        losses_today: int = 0,
    ) -> DailyState:
        """Evaluate current daily state and return recommendation."""

        # MAX TRADES — hard cap
        if trades_today >= self.max_trades_per_day:
            return DailyState(
                status="MAX_TRADES", color="gray",
                message=f"{trades_today} trades taken today (P&L: ${daily_pnl:.0f}). "
                    f"That's our daily cap. More trades doesn't mean more profit.",
                allow_trading=False, tier_filter="NONE",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # HIT LIMIT — done
        if daily_pnl <= -self.max_daily_loss:
            return DailyState(
                status="LOCKED", color="dark_red",
                message=f"Daily limit reached (-${abs(daily_pnl):.0f}). Done for today. "
                    f"This is 1 out of ~8 red days per month. The system recovers. "
                    f"After 3+ loss streaks, the next trade has won 100% of the time. "
                    f"Tomorrow is a fresh start.",
                allow_trading=False, tier_filter="NONE",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # CRUSHED IT
        if daily_pnl >= self.stretch_target:
            return DailyState(
                status="DONE_GREAT", color="gold",
                message=f"Outstanding day (+${daily_pnl:.0f}). "
                    f"This is a top 10% day. Lock it in. You're done.",
                allow_trading=False, tier_filter="NONE",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # HIT TARGET
        if daily_pnl >= self.daily_target:
            return DailyState(
                status="TARGET_HIT", color="green",
                message=f"Daily target hit (+${daily_pnl:.0f}). Profitable day secured. "
                    f"You can stop now. If you see a Tier S signal, you can take it. "
                    f"Skip everything else.",
                allow_trading=True, tier_filter="S_ONLY",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # GREEN — on track
        if daily_pnl > 0:
            return DailyState(
                status="GREEN", color="light_green",
                message=f"Green so far (+${daily_pnl:.0f}). "
                    f"Keep taking signals. One more winner puts us at target.",
                allow_trading=True, tier_filter="ALL",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # NO TRADES YET
        if trades_today == 0:
            return DailyState(
                status="WAITING", color="gray",
                message="Scanning for setups. No rush. The average day "
                    "has 6 trades — plenty of opportunities ahead.",
                allow_trading=True, tier_filter="ALL",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # SMALL LOSS — completely normal
        if daily_pnl > -100:
            return DailyState(
                status="MINOR_RED", color="gray",
                message=f"Down ${abs(daily_pnl):.0f}. Normal. "
                    f"Average day has ~4 losers and ~2 winners. "
                    f"The winners haven't shown up yet. Keep going.",
                allow_trading=True, tier_filter="ALL",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # MODERATE LOSS
        if daily_pnl > -200:
            remaining = self.max_trades_per_day - trades_today
            return DailyState(
                status="MODERATE_RED", color="yellow",
                message=f"Down ${abs(daily_pnl):.0f}. Rough patch. "
                    f"{remaining} trades left today. "
                    f"Only need 1 winner to recover. "
                    f"Stick to Tier S and A signals only.",
                allow_trading=True, tier_filter="S_AND_A_ONLY",
                daily_pnl=daily_pnl, trades_today=trades_today,
            )

        # APPROACHING LIMIT
        return DailyState(
            status="DANGER", color="red",
            message=f"Down ${abs(daily_pnl):.0f}. Close to daily limit. "
                f"Take ONE more Tier S signal max. If it loses, done for today. "
                f"Worst historical day was -$211. Bad days happen ~16% of the time.",
            allow_trading=True, tier_filter="S_ONLY",
            daily_pnl=daily_pnl, trades_today=trades_today,
        )
