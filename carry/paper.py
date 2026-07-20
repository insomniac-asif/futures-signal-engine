"""Carry paper-validation harness — the bridge from backtest to deployable.

    python -m carry.paper          # accrue today's realized funding, print track record
    python -m carry.paper --reset  # (re)open the paper position now

Opens a paper delta-neutral position (long spot + short perp) of fixed notional per
coin, then each run pulls the REAL funding prints since last run and accrues the
funding actually collected — building an honest, live, out-of-sample track record of
realized carry vs the backtest's ~10%. No capital, no trades. After ~30-60 days this
says whether the edge is real enough to deploy tiny real money behind the kill-switch.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from carry.hl import _info, DATA

COINS = ["BTC", "ETH", "SOL"]
NOTIONAL = 10_000.0                     # paper notional per coin (USD)
RT_COST = 4 * (5.0 + 1.0) / 1e4         # round-trip cost frac (matches research.py)
HRS_Y = 24 * 365
STATE = DATA / "paper_state.json"
LEDGER = DATA / "paper_ledger.jsonl"


def _funding_since(coin: str, start_ms: int) -> tuple[float, int]:
    """Sum of hourly funding rates since start_ms (shorts receive when >0); returns
    (summed_rate, last_time_ms)."""
    now = int(time.time() * 1000)
    total, last = 0.0, start_ms
    cur = start_ms
    while cur < now:
        batch = _info({"type": "fundingHistory", "coin": coin, "startTime": cur, "endTime": now}) or []
        if not batch:
            break
        for e in batch:
            if e["time"] > start_ms:
                total += float(e["fundingRate"])
                last = max(last, e["time"])
        if len(batch) < 500 or batch[-1]["time"] <= cur:
            break
        cur = batch[-1]["time"] + 1
    return total, last


def _load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def run(reset: bool = False) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    st = _load()
    now_ms = int(time.time() * 1000)
    if reset or not st:
        seed_ms = now_ms - 7 * 86400 * 1000      # seed with trailing 7d real funding, then track forward
        st = {"opened": datetime.now(timezone.utc).isoformat(), "opened_ms": seed_ms,
              "notional_per_coin": NOTIONAL, "coins": COINS,
              "last_ms": {c: seed_ms for c in COINS}, "cum_funding": {c: 0.0 for c in COINS}}
        STATE.write_text(json.dumps(st, indent=2))
        return run(reset=False)                  # immediately accrue the seeded window

    added = {}
    for c in st["coins"]:
        rate_sum, last = _funding_since(c, st["last_ms"][c])
        st["cum_funding"][c] += rate_sum * st["notional_per_coin"]   # $ collected this period
        st["last_ms"][c] = last
        added[c] = round(rate_sum * st["notional_per_coin"], 2)

    days = (now_ms - st["opened_ms"]) / 86400000
    total_notional = st["notional_per_coin"] * len(st["coins"])
    cum = sum(st["cum_funding"].values())
    open_cost = RT_COST * total_notional                            # one-time entry, paid once
    net = cum - open_cost
    yrs = max(days / 365, 1e-9)
    realized_apy = cum / total_notional / yrs * 100
    net_apy = net / total_notional / yrs * 100
    STATE.write_text(json.dumps(st, indent=2))
    rec = {"asof": datetime.now(timezone.utc).isoformat(), "days_live": round(days, 2),
           "added_today": added, "cum_funding_usd": round(cum, 2),
           "realized_apy_pct": round(realized_apy, 2), "net_apy_pct_after_open_cost": round(net_apy, 2),
           "backtest_expected_apy_pct": 8.9, "per_coin_cum": {k: round(v, 2) for k, v in st["cum_funding"].items()}}
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


if __name__ == "__main__":
    print(json.dumps(run("--reset" in sys.argv), indent=2))
