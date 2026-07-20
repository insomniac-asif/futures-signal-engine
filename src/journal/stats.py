"""Win rate and PnL calculations -- correct, real-time, no bugs.

Effective WR includes open positions weighted by proximity to target.
Daily PnL includes unrealized P&L from open positions.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

ET = ZoneInfo("US/Eastern")


def calculate_win_rate(closed_trades: list[dict], open_trades: list[dict] | None = None) -> dict[str, Any]:
    """Calculate win rate with optional open trade weighting.

    Closed WR = wins / closed_trades (standard).
    Effective WR = includes open trades weighted by how close to target/stop.
    """
    open_trades = open_trades or []
    wins = sum(1 for t in closed_trades if (t.get("realized_pnl_dollars") or 0) > 0)
    losses = len(closed_trades) - wins
    closed_wr = wins / len(closed_trades) if closed_trades else 0.0

    # Effective WR with open trade weighting
    total_weight = float(wins)  # each closed win = 1.0
    total_count = len(closed_trades)

    open_winning = 0
    open_losing = 0
    for t in open_trades:
        upnl = t.get("upnl", 0)
        if upnl is None:
            upnl = 0
        total_count += 1
        if upnl > 0:
            open_winning += 1
            # Weight by how close to target
            target_dist = abs(t.get("target_price", 0) - t.get("entry_price", 0))
            if target_dist > 0:
                weight = min(upnl / (target_dist * t.get("point_value", 5.0) * t.get("qty", 1)), 1.0)
            else:
                weight = 0.5
            total_weight += weight
        else:
            open_losing += 1
            # Partial loss weight
            total_weight += 0.0  # losing open trade = 0

    effective_wr = total_weight / total_count if total_count > 0 else 0.0

    return {
        "closed_wr": round(closed_wr, 4),
        "effective_wr": round(effective_wr, 4),
        "total_trades": total_count,
        "closed_trades": len(closed_trades),
        "open_trades": len(open_trades),
        "wins": wins,
        "losses": losses,
        "open_winning": open_winning,
        "open_losing": open_losing,
    }


def calculate_stats(
    trades: list[dict[str, Any]],
    window: int | None = None,
) -> dict[str, Any]:
    """Calculate rolling statistics over a list of trades.

    Args:
        trades: List of trade dicts. Each must have at least a 'pnl' key.
        window: If provided, only use the last N trades.

    Returns:
        Dict with total_trades, win_rate, net_pnl, profit_factor, avg_win,
        avg_loss, expectancy, max_consecutive_losses, setup_breakdown.
    """
    if window and len(trades) > window:
        trades = trades[-window:]

    total = len(trades)
    if total == 0:
        return {
            "total_trades": 0, "win_rate": 0, "net_pnl": 0,
            "profit_factor": 0, "avg_win": 0, "avg_loss": 0,
            "expectancy": 0, "max_consecutive_losses": 0,
            "setup_breakdown": {},
        }

    wins = [t for t in trades if (t.get("pnl") or 0) > 0]
    losses = [t for t in trades if (t.get("pnl") or 0) <= 0]
    win_pnls = [t["pnl"] for t in wins]
    loss_pnls = [abs(t["pnl"]) for t in losses if t.get("pnl", 0) < 0]
    net_pnl = sum(t.get("pnl", 0) for t in trades)

    gross_wins = sum(win_pnls) if win_pnls else 0
    gross_losses = sum(loss_pnls) if loss_pnls else 0
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")

    avg_win = sum(win_pnls) / len(win_pnls) if win_pnls else 0
    avg_loss = sum(loss_pnls) / len(loss_pnls) if loss_pnls else 0
    win_rate = len(wins) / total

    expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)

    # Max consecutive losses
    max_consec = 0
    current_streak = 0
    for t in trades:
        if (t.get("pnl") or 0) <= 0:
            current_streak += 1
            max_consec = max(max_consec, current_streak)
        else:
            current_streak = 0

    # Setup breakdown
    breakdown: dict[str, dict[str, Any]] = {}
    for t in trades:
        setup = t.get("setup_type", "UNKNOWN")
        if setup not in breakdown:
            breakdown[setup] = {"trades": 0, "wins": 0, "net_pnl": 0.0}
        breakdown[setup]["trades"] += 1
        pnl = t.get("pnl", 0)
        breakdown[setup]["net_pnl"] += pnl
        if pnl > 0:
            breakdown[setup]["wins"] += 1

    return {
        "total_trades": total,
        "win_rate": win_rate,
        "net_pnl": net_pnl,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "max_consecutive_losses": max_consec,
        "setup_breakdown": breakdown,
    }


def calculate_daily_pnl(closed_trades: list[dict], open_trades: list[dict] | None = None,
                         today: date | None = None) -> dict[str, Any]:
    """Calculate today's P&L including unrealized.

    Filters closed trades to today's date. Includes all open trades.
    """
    open_trades = open_trades or []
    today = today or datetime.now(ET).date()
    today_str = today.strftime("%Y-%m-%d")

    # Filter to today's closed trades
    today_closed = []
    for t in closed_trades:
        exit_time = t.get("exit_time", "")
        if exit_time and exit_time.startswith(today_str):
            today_closed.append(t)

    realized = sum(t.get("realized_pnl_dollars", 0) for t in today_closed)
    commissions = sum(t.get("commission_rt", 0) for t in today_closed)
    unrealized = sum(t.get("upnl", 0) or 0 for t in open_trades)

    return {
        "realized_pnl": round(realized, 2),
        "unrealized_pnl": round(unrealized, 2),
        "total_pnl": round(realized + unrealized, 2),
        "commissions": round(commissions, 2),
        "net_pnl": round(realized + unrealized - commissions, 2),
        "trade_count": len(today_closed) + len(open_trades),
        "closed_count": len(today_closed),
        "open_count": len(open_trades),
        "last_updated": datetime.now(ET).isoformat(),
    }
