"""Carry go-live GATE — pre-committed deploy criteria, decided NOW while unemotional.

Reads the live paper-validation ledger and emits DEPLOY-CANDIDATE vs NOT YET by RULE,
so when the funding regime turns green you deploy by criteria, not by excitement.
Real capital goes in ONLY when ALL of these hold — and even then: human review, tiny
size, tested kill-switch. The discipline is the edge; this protects it from you.
"""
from __future__ import annotations

import json
from pathlib import Path

LEDGER = Path(__file__).resolve().parent / "data" / "paper_ledger.jsonl"
MIN_DAYS = 28                       # a full month of forward, out-of-sample paper carry
MIN_REALIZED_ON_CAPITAL_PCT = 3.0   # the regime is genuinely paying, on REAL capital (not notional)


def _latest() -> dict:
    try:
        lines = [ln for ln in LEDGER.read_text().splitlines() if ln.strip()]
        return json.loads(lines[-1]) if lines else {}
    except Exception:
        return {}


def gate() -> dict:
    e = _latest()
    if not e:
        return {"decision": "NO DATA", "note": "paper harness has not run yet"}
    days = e.get("days_live", 0) or 0
    realized_on_capital = (e.get("realized_apy_pct", 0) or 0) / 2.0   # on-capital ~ half the notional figure
    checks = {
        f"live_>=_{MIN_DAYS}d": days >= MIN_DAYS,
        f"realized_on_capital_>=_{MIN_REALIZED_ON_CAPITAL_PCT}pct": realized_on_capital >= MIN_REALIZED_ON_CAPITAL_PCT,
        "cumulative_positive": (e.get("cum_funding_usd", 0) or 0) > 0,
    }
    go = all(checks.values())
    return {"decision": "DEPLOY-CANDIDATE (human review + tiny size + kill-switch)" if go else "NOT YET",
            "days_live": round(days, 1),
            "realized_apy_on_capital_pct": round(realized_on_capital, 2),
            "cum_funding_usd": round(e.get("cum_funding_usd", 0) or 0, 2),
            "checks": checks,
            "unmet": [k for k, v in checks.items() if not v]}


if __name__ == "__main__":
    print(json.dumps(gate(), indent=2))
