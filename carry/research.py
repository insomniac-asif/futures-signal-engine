"""Funding/basis carry researcher (lane 1) — net-of-cost, honest, dream-callable.

    python -m carry.research [--refresh]

Delta-neutral carry = long spot + short perp, collect funding. Returns are on
NOTIONAL and linear in capital. The risk that matters is the TAIL (negative-funding
shocks, basis blowout, ADL), NOT the smooth funding stream — so the funding-Sharpe is
labeled 'naive' and the verdict requires the net edge to be stable across BOTH halves.
Proposes to ABL's strategy_proposals queue ONLY if it clears the bar. Never trades.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from carry.hl import funding_history

COINS = ["BTC", "ETH", "SOL"]
FEE_BPS, SLIP_BPS, LEGS_RT = 5.0, 1.0, 4          # per leg/side taker fee + slippage; legs/round-trip
HRS_Y = 24 * 365
RT_COST = LEGS_RT * (FEE_BPS + SLIP_BPS) / 1e4    # round-trip cost as a fraction of notional
PROPOSALS = Path.home() / "abl-fused" / "odysseus" / "data" / "abl" / "strategy_proposals_carry.json"


def _net_apy(r) -> tuple[float, float]:
    yrs = max(len(r) / HRS_Y, 1e-9)
    gross = float(r.mean()) * HRS_Y
    return gross, gross - RT_COST / yrs            # one round trip amortized over the window


def stats(df) -> dict:
    if df.empty or len(df) < 24 * 30:
        return {"hours": len(df), "note": "insufficient data"}
    r = df["fundingRate"]
    gross, net = _net_apy(r)
    half = len(r) // 2
    _, net_h1 = _net_apy(r.iloc[:half])
    _, net_h2 = _net_apy(r.iloc[half:])
    cum = r.cumsum()
    dd = float((cum - cum.cummax()).min())
    worst_week = float(r.rolling(24 * 7).sum().min())
    sharpe = float(r.mean() / r.std() * np.sqrt(HRS_Y)) if r.std() > 0 else 0.0
    net_on_capital = net / 2.0                                   # worst case: both legs separately funded
    gross_gated = float(r.where(r.rolling(72).mean() > 0, 0.0).mean()) * HRS_Y  # only positive-trailing regimes
    return {
        "years": round(len(r) / HRS_Y, 2),
        "pct_funding_positive": round(float((r > 0).mean()) * 100, 1),
        "gross_apy_pct": round(gross * 100, 2),
        "net_apy_pct": round(net * 100, 2),
        "net_h1_pct": round(net_h1 * 100, 2),
        "net_h2_pct": round(net_h2 * 100, 2),
        "funding_sharpe_naive": round(sharpe, 1),
        "net_apy_on_capital_floor_pct": round(net_on_capital * 100, 2),
        "gross_apy_regime_gated_pct": round(gross_gated * 100, 2),
        "cum_funding_maxdd_pct": round(dd * 100, 2),
        "worst_7d_funding_pct": round(worst_week * 100, 3),
        "stable_positive": bool(net > 0 and net_h1 > 0 and net_h2 > 0),
    }


def research(refresh: bool = False) -> dict:
    per = {}
    for c in COINS:
        try:
            per[c] = stats(funding_history(c, refresh=refresh))
        except Exception as e:  # noqa: BLE001
            per[c] = {"error": str(e)}
    ok = [c for c, s in per.items() if s.get("stable_positive")]
    out = {"asof": datetime.now(timezone.utc).isoformat(), "roundtrip_cost_pct": round(RT_COST * 100, 3),
           "per_coin": per, "survivors": ok,
           "verdict": ("stable net-of-cost carry pulse on: " + ", ".join(ok)
                       if ok else "no stable net-of-cost carry edge at current funding")}
    if ok:
        _propose(out)
    return out


def _propose(out: dict) -> None:
    try:
        q = json.loads(PROPOSALS.read_text())
    except Exception:
        q = {"method": "funding-basis-carry", "proposals": [],
             "caveats": ["delta-neutral; returns on NOTIONAL, LINEAR in capital (small size = lunch money)",
                         "naive funding-Sharpe IGNORES the real risk — negative-funding shock / basis "
                         "blowout / ADL; size for worst_7d + a blowout, NOT the mean",
                         "HUMAN_REQUIRED: paper-validate vs live funding prints, behind order_gate + "
                         "kill-switch, before any capital. ABL never trades."]}
    q["asof"] = out["asof"]
    q["proposals"].append({"survivors": out["survivors"],
                           "stats": {c: out["per_coin"][c] for c in out["survivors"]}})
    PROPOSALS.write_text(json.dumps(q, indent=2), encoding="utf-8")


if __name__ == "__main__":
    print(json.dumps(research("--refresh" in sys.argv), indent=2))
