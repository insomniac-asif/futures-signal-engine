"""Prop-eval pass-probability Monte Carlo (run: python -m propeval.sim).

Bootstraps the strategy's empirical DAILY P&L distribution (from SIM_EVAL's trade
log) through a LucidFlex-style 50k eval — EOD trailing drawdown $2k (the exact
DrawdownTracker now live in the engine), daily loss limit, profit target, min days,
and the 30% consistency rule — to estimate P(pass), how you fail, and pass-EV after
the eval fee. The honest catch (stated loudly): the input is one positive ~12-day
window, so this is OPTIMISTIC; if the distribution doesn't persist, real P(pass) is
lower. A crisp falsifiable read on whether the engine clears the rules, not hope.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from src.risk.drawdown import DrawdownTracker, DrawdownStatus

SIM = Path.home() / "futures" / "data" / "sims" / "SIM_EVAL.json"
# LucidFlex 50k-ish rule set (parameterized; defaults are conservative/representative)
START, TARGET, TRAIL = 50_000.0, 3_000.0, 2_000.0
DAILY_LOSS_LIMIT, MIN_DAYS, CONSISTENCY, FEE = 1_250.0, 5, 0.30, 135.0
MAX_DAYS, PATHS = 30, 20_000
# value of passing: a first payout on a 50k funded account (conservative)
PASS_VALUE = 2_000.0


def daily_pnls() -> list[float]:
    d = json.loads(SIM.read_text())
    by_day: dict[str, float] = {}
    for t in d.get("trade_log", []):
        day = (t.get("exit_time") or "")[:10]
        if day:
            by_day[day] = by_day.get(day, 0.0) + (t.get("realized_pnl_dollars") or 0.0)
    return list(by_day.values())


def _simulate_one(pnls: list[float], rng: random.Random) -> str:
    eq = START
    t = DrawdownTracker(starting_equity=START, max_drawdown=TRAIL)
    wins: list[float] = []
    for day in range(1, MAX_DAYS + 1):
        pnl = rng.choice(pnls)
        if pnl <= -DAILY_LOSS_LIMIT:
            return "fail_daily_limit"
        eq += pnl
        if pnl > 0:
            wins.append(pnl)
        if t.update_eod(_date(day), eq).status == DrawdownStatus.BREACHED:
            return "fail_trailing_dd"
        profit = eq - START
        if profit >= TARGET and day >= MIN_DAYS:
            # consistency: largest winning day must be <= CONSISTENCY * total profit
            if not wins or max(wins) <= CONSISTENCY * profit:
                return "pass"
            # else keep trading to dilute the big day
    return "timeout_no_target"


def _date(day: int):
    from datetime import date, timedelta
    return date(2026, 1, 1) + timedelta(days=day)


def run(paths: int = PATHS) -> dict:
    pnls = daily_pnls()
    rng = random.Random(42)
    outcomes: dict[str, int] = {}
    for _ in range(paths):
        o = _simulate_one(pnls, rng)
        outcomes[o] = outcomes.get(o, 0) + 1
    p_pass = outcomes.get("pass", 0) / paths
    pass_ev = p_pass * PASS_VALUE - FEE
    return {
        "input_days": len(pnls),
        "input_mean_daily_pnl": round(sum(pnls) / len(pnls), 2),
        "rules": {"target": TARGET, "trailing_dd": TRAIL, "daily_loss_limit": DAILY_LOSS_LIMIT,
                  "min_days": MIN_DAYS, "consistency": CONSISTENCY, "fee": FEE},
        "paths": paths,
        "p_pass": round(p_pass, 3),
        "p_fail_trailing_dd": round(outcomes.get("fail_trailing_dd", 0) / paths, 3),
        "p_fail_daily_limit": round(outcomes.get("fail_daily_limit", 0) / paths, 3),
        "p_timeout": round(outcomes.get("timeout_no_target", 0) / paths, 3),
        "pass_ev_after_fee": round(pass_ev, 2),
        "verdict": (f"pass-EV +${pass_ev:.0f} (clears the ${FEE:.0f} fee)" if pass_ev > 0
                    else f"pass-EV -${abs(pass_ev):.0f} (does NOT clear the ${FEE:.0f} fee)"),
        "caveat": "input = one positive ~12-day window -> OPTIMISTIC; real P(pass) is lower if the "
                  "distribution doesn't persist. This is the ceiling, not the expectation.",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
