"""Liquidation-cascade FADE researcher (run: python -m liqfade.research [--refresh]).

Proxy for a forced-liquidation cascade: a fast intra-bar overshoot (>=DROP move vs
the prior close) that closes back with a rejection wick (the cascade exhausting).
Fade it — long the down-spike, short the up-spike — stop beyond the wick, target a
partial snap-back, time-stop. Net of HL perp taker fees + slippage. Train/OOS split.
Surfaces to ABL's queue only if the edge is stable. Never trades.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

INFO = "https://api.hyperliquid.xyz/info"
DATA = Path(__file__).resolve().parent / "data"
COINS = ["BTC", "ETH", "SOL"]
FEE_BPS, SLIP_BPS = 4.5, 1.0       # HL perp taker fee + slippage, per side
DROP = 0.005                        # >=0.5% intra-bar overshoot vs prior close = cascade proxy
RR, HOLD = 1.0, 12                  # target = RR*risk; time-stop after HOLD bars
PROPOSALS = Path.home() / "abl-fused" / "odysseus" / "data" / "abl" / "strategy_proposals_liqfade.json"


def _info(p: dict, tries: int = 4):
    for i in range(tries):
        try:
            req = urllib.request.Request(INFO, data=json.dumps(p).encode(),
                                         headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=40).read())
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 + i)


def candles(coin: str, interval: str = "5m", days: int = 365, refresh: bool = False) -> pd.DataFrame:
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / f"{coin}_{interval}.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    now = int(time.time() * 1000)
    target = now - days * 86400 * 1000
    rows: list[dict] = []
    end, seen = now, set()
    while end > target:                       # HL caps ~5000 candles/call -> page BACKWARD by endTime
        b = _info({"type": "candleSnapshot", "req": {"coin": coin, "interval": interval,
                                                     "startTime": target, "endTime": end}})
        if not b:
            break
        new = [r for r in b if r["t"] not in seen]
        if not new:
            break
        seen.update(r["t"] for r in new)
        rows = new + rows
        earliest = min(r["t"] for r in b)
        if earliest <= target:
            break
        end = earliest - 1
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    for c in ("o", "h", "l", "c", "v"):
        df[c] = df[c].astype(float)
    df = df.drop_duplicates("t").set_index("t").sort_index()[["o", "h", "l", "c", "v"]]
    df.columns = ["open", "high", "low", "close", "volume"]
    df.to_parquet(cache)
    return df


def _resolve(fut, side, entry, stop, target, trades):
    fee = 2 * FEE_BPS / 1e4
    for b in fut:
        if side == "long":
            if b.low <= stop:
                return trades.append((stop / entry - 1) - fee)
            if b.high >= target:
                return trades.append((target / entry - 1) - fee)
        else:
            if b.high >= stop:
                return trades.append((1 - stop / entry) - fee)
            if b.low <= target:
                return trades.append((1 - target / entry) - fee)
    if fut:
        last = fut[-1].close
        trades.append(((last / entry - 1) if side == "long" else (1 - last / entry)) - fee)


def signals(df) -> list[float]:
    trades: list[float] = []
    rows = list(df.itertuples())
    for i in range(1, len(rows) - 1):
        b, prev = rows[i], rows[i - 1].close
        rng = b.high - b.low
        if rng <= 0:
            continue
        if (prev - b.low) / prev >= DROP and b.close > b.low + 0.5 * rng:      # down cascade -> fade long
            entry = b.close * (1 + SLIP_BPS / 1e4)
            stop = b.low * (1 - 2 / 1e4)
            _resolve(rows[i + 1:i + 1 + HOLD], "long", entry, stop, entry + RR * (entry - stop), trades)
        elif (b.high - prev) / prev >= DROP and b.close < b.high - 0.5 * rng:  # up cascade -> fade short
            entry = b.close * (1 - SLIP_BPS / 1e4)
            stop = b.high * (1 + 2 / 1e4)
            _resolve(rows[i + 1:i + 1 + HOLD], "short", entry, stop, entry - RR * (stop - entry), trades)
    return trades


def stats(trades: list[float]) -> dict:
    if not trades:
        return {"n": 0}
    r = pd.Series(trades)
    n = len(r)
    wins, losses = r[r > 0], r[r <= 0]
    pf = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else None
    eq = (1 + r).cumprod()
    return {"n": n, "win_pct": round(float((r > 0).mean()) * 100, 1),
            "net_ret_pct": round(float(r.sum()) * 100, 2),
            "avg_bps_per_trade": round(float(r.mean()) * 1e4, 1),
            "pf": round(pf, 2) if pf else None,
            "maxdd_pct": round(float((eq / eq.cummax() - 1).min()) * 100, 2)}


def research(refresh: bool = False) -> dict:
    per = {}
    for c in COINS:
        try:
            df = candles(c, refresh=refresh)
            half = len(df) // 2
            tr, oos = signals(df.iloc[:half]), signals(df.iloc[half:])
            st_tr, st_oos = stats(tr), stats(oos)
            per[c] = {"train": st_tr, "oos": st_oos,
                      "stable_positive": bool((st_tr.get("avg_bps_per_trade") or -1) > 0
                                              and (st_oos.get("avg_bps_per_trade") or -1) > 0)}
        except Exception as e:  # noqa: BLE001
            per[c] = {"error": str(e)}
    ok = [c for c, s in per.items() if s.get("stable_positive")]
    out = {"asof": datetime.now(timezone.utc).isoformat(), "per_coin": per, "survivors": ok,
           "verdict": ("stable net-of-cost liq-fade edge on: " + ", ".join(ok)
                       if ok else "no stable net-of-cost liquidation-fade edge")}
    if ok:
        try:
            q = json.loads(PROPOSALS.read_text())
        except Exception:
            q = {"method": "liquidation-fade", "proposals": [],
                 "caveats": ["cascade proxy = intra-bar overshoot + rejection wick, NOT true liq data",
                             "you can be run over when the cascade continues — size for that",
                             "HUMAN_REQUIRED; paper-validate; ABL never trades"]}
        q["asof"] = out["asof"]
        q["proposals"].append({"survivors": ok, "stats": {c: per[c] for c in ok}})
        PROPOSALS.write_text(json.dumps(q, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(research("--refresh" in sys.argv), indent=2))
