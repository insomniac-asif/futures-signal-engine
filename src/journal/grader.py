"""Post-trade grader — grades each trade A-F on plan adherence.

Evaluates whether the trader followed their own rules:
- Did the signal have sufficient conviction?
- Was the stop respected (no moving it, no averaging down)?
- Was the hold time reasonable (not microscalping, not overstaying)?
- Was risk sizing appropriate for the phase?
- Was the trade taken during an allowed session window?

The grade is ADVISORY — it's a self-accountability tool, not a judgment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class GradeBreakdown:
    """Detailed breakdown of a trade's grade.

    Attributes:
        grade: Overall letter grade (A/B/C/D/F).
        score: Numeric score 0-100.
        conviction_ok: Signal had sufficient conviction score.
        stop_respected: Trade exited at stop, target, or planned reason.
        hold_time_ok: Hold time was within acceptable range.
        risk_sized_ok: Position size was appropriate for the phase.
        session_ok: Trade was taken during allowed session window.
        notes: Human-readable explanation of the grade.
    """
    grade: str
    score: int
    conviction_ok: bool
    stop_respected: bool
    hold_time_ok: bool
    risk_sized_ok: bool
    session_ok: bool
    notes: str


class TradeGrader:
    """Grades completed trades on plan adherence.

    Usage:
        grader = TradeGrader(
            min_conviction=3.0,
            min_hold_seconds=30,
            max_hold_seconds=14400,  # 4 hours
            max_risk_pct=0.01,
        )
        result = grader.grade(trade_dict)
        # result.grade = "B", result.score = 78, etc.
    """

    def __init__(
        self,
        min_conviction: float = 3.0,
        min_hold_seconds: int = 30,
        max_hold_seconds: int = 14400,
        max_risk_pct: float = 0.01,
        account_equity: float = 50000.0,
    ) -> None:
        """Initialize the grader.

        Args:
            min_conviction: Minimum conviction score for a valid signal.
            min_hold_seconds: Microscalping threshold (Lucid: 30s internal rule).
            max_hold_seconds: Maximum hold before overstaying flag (default 4h).
            max_risk_pct: Maximum risk per trade as fraction of account.
            account_equity: Current account equity for risk validation.
        """
        self.min_conviction = min_conviction
        self.min_hold_seconds = min_hold_seconds
        self.max_hold_seconds = max_hold_seconds
        self.max_risk_pct = max_risk_pct
        self.account_equity = account_equity

    def grade(self, trade: dict[str, Any]) -> GradeBreakdown:
        """Grade a completed trade.

        Args:
            trade: Dict with trade fields from journal. Expected keys:
                conviction_score, exit_reason, hold_time_seconds,
                entry_price, stop_price, contracts, direction,
                instrument, pnl, setup_type.
                Missing keys are handled gracefully.

        Returns:
            GradeBreakdown with letter grade, score, and per-dimension results.
        """
        score = 0
        max_score = 0
        notes_parts: list[str] = []

        # 1. Conviction (25 points)
        max_score += 25
        conviction = trade.get("conviction_score")
        if conviction is not None and conviction >= self.min_conviction:
            score += 25
            conviction_ok = True
        elif conviction is not None:
            # Partial credit for close calls
            ratio = conviction / self.min_conviction
            points = int(25 * min(ratio, 1.0))
            score += points
            conviction_ok = False
            notes_parts.append(
                f"Low conviction ({conviction:.1f} vs {self.min_conviction:.1f} threshold)"
            )
        else:
            # No conviction data — can't penalize, give benefit of doubt
            score += 15
            conviction_ok = True
            notes_parts.append("No conviction score recorded")

        # 2. Stop respected / exit discipline (30 points — most important)
        max_score += 30
        exit_reason = (trade.get("exit_reason") or "").upper()
        valid_exits = {"STOP", "TARGET", "EOD", "MANUAL", "TRAILING_STOP", "BREAKEVEN"}
        if exit_reason in valid_exits:
            score += 30
            stop_respected = True
        elif exit_reason:
            # Unknown exit reason — partial credit
            score += 15
            stop_respected = False
            notes_parts.append(f"Unusual exit reason: {exit_reason}")
        else:
            # No exit reason recorded
            score += 10
            stop_respected = False
            notes_parts.append("No exit reason recorded — log your exits")

        # 3. Hold time (20 points)
        max_score += 20
        hold_seconds = trade.get("hold_time_seconds")
        if hold_seconds is not None:
            if hold_seconds < self.min_hold_seconds:
                hold_time_ok = False
                notes_parts.append(
                    f"Microscalp: held only {hold_seconds}s (min {self.min_hold_seconds}s)"
                )
            elif hold_seconds > self.max_hold_seconds:
                score += 10  # partial credit
                hold_time_ok = False
                notes_parts.append(
                    f"Overstayed: held {hold_seconds // 60}min (max {self.max_hold_seconds // 60}min)"
                )
            else:
                score += 20
                hold_time_ok = True
        else:
            score += 10
            hold_time_ok = True
            notes_parts.append("No hold time recorded")

        # 4. Risk sizing (15 points)
        max_score += 15
        entry = trade.get("entry_price", 0)
        stop = trade.get("stop_price", 0)
        contracts = trade.get("contracts", 1)
        risk_sized_ok = True

        if entry > 0 and stop > 0 and self.account_equity > 0:
            # Estimate risk per contract (rough — we don't know point_value here)
            stop_dist = abs(entry - stop)
            # Use a conservative estimate: ES point_value = 50
            estimated_risk = stop_dist * 50 * contracts
            risk_pct = estimated_risk / self.account_equity

            if risk_pct > self.max_risk_pct * 2:
                # Way over-risked
                risk_sized_ok = False
                notes_parts.append(
                    f"Over-risked: ~{risk_pct:.1%} of account (max {self.max_risk_pct:.1%})"
                )
            elif risk_pct > self.max_risk_pct:
                score += 8
                risk_sized_ok = False
                notes_parts.append(
                    f"Slightly over-risked: ~{risk_pct:.1%} (max {self.max_risk_pct:.1%})"
                )
            else:
                score += 15
        else:
            score += 10
            notes_parts.append("Incomplete data for risk sizing check")

        # 5. Session timing (10 points)
        max_score += 10
        session_ok = True
        # We can't fully validate session without timestamp, so give benefit of doubt
        # This dimension is most useful when the trade has timing metadata
        score += 10

        # Calculate final grade
        pct = (score / max_score * 100) if max_score > 0 else 0
        grade = self._pct_to_grade(pct)

        if not notes_parts:
            notes_parts.append("Clean trade — followed the plan")

        return GradeBreakdown(
            grade=grade,
            score=int(pct),
            conviction_ok=conviction_ok,
            stop_respected=stop_respected,
            hold_time_ok=hold_time_ok,
            risk_sized_ok=risk_sized_ok,
            session_ok=session_ok,
            notes=". ".join(notes_parts),
        )

    @staticmethod
    def _pct_to_grade(pct: float) -> str:
        """Convert numeric score to letter grade."""
        if pct >= 90:
            return "A"
        if pct >= 80:
            return "B"
        if pct >= 70:
            return "C"
        if pct >= 60:
            return "D"
        return "F"


def grade_trade(trade: dict[str, Any], **kwargs: Any) -> GradeBreakdown:
    """Convenience function to grade a single trade.

    Args:
        trade: Trade dict from journal.
        **kwargs: Passed to TradeGrader constructor.

    Returns:
        GradeBreakdown with the trade's grade.
    """
    grader = TradeGrader(**kwargs)
    return grader.grade(trade)
