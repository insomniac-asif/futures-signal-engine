"""Backtest Powell trades' MECHANICAL kernel net-of-cost on NQ.

Tests ONLY the falsifiable skeleton the extraction could pin down: a 10:00-ET
key-open liquidity-sweep fade — in the NY AM window, sweep the overnight/pre-market
high (or low), reverse with a rejection-block close, fade it, stop beyond the swept
extreme, target a fixed RR. Powell's high-conviction filters (bias, the 'right'
manipulation leg, fib anchor, which confluence counts) are discretionary/hindsight
and are NOT mechanizable — so a positive result here belongs to OUR rules, not his
method; a negative result is the honest floor.

Costs: 0.25pt (1 tick) adverse slippage each side + $4 round-turn commission; $20/pt (NQ).
Split: train <=2024, OOS >=2025 (read the verdict off OOS). One trade/day max.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "historical" / "NQ_5m_clean.parquet"
PT = 20.0          # $ per NQ point
SLIP = 0.25        # adverse slippage each side (points)
COMMISSION = 4.0   # $ round turn
AM_START, AM_END = "09:30", "11:30"


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    return df[~df.index.duplicated()].sort_index()


def _rec(trades, side, entry, exit_px, ts, reason):
    gross = (entry - exit_px) if side == "short" else (exit_px - entry)
    net_pts = gross - SLIP                 # exit slippage
    trades.append({"ts": ts, "side": side, "reason": reason,
                   "net_pts": net_pts, "net_usd": net_pts * PT - COMMISSION})


def _resolve(future, side, entry, stop, target, ts, trades):
    for b in future:                       # stop checked before target (conservative)
        if side == "short":
            if b.high >= stop:
                return _rec(trades, side, entry, stop, ts, "stop")
            if b.low <= target:
                return _rec(trades, side, entry, target, ts, "target")
        else:
            if b.low <= stop:
                return _rec(trades, side, entry, stop, ts, "stop")
            if b.high >= target:
                return _rec(trades, side, entry, target, ts, "target")
    if future:
        _rec(trades, side, entry, future[-1].close, ts, "timeout")


def signals(df: pd.DataFrame, rr: float, stop_buf: float = 1.0) -> list[dict]:
    trades: list[dict] = []
    for _, d in df.groupby(df.index.date):
        pre = d.between_time("00:00", "09:29")
        am = d.between_time(AM_START, AM_END)
        if len(pre) < 5 or len(am) < 3:
            continue
        pmh, pml = pre["high"].max(), pre["low"].min()
        bars = list(am.itertuples())
        for i, b in enumerate(bars):
            # SHORT: sweep above pre-market high, bearish close back below
            if b.high > pmh and b.close < pmh and b.close < b.open:
                entry = b.close - SLIP
                stop = b.high + stop_buf
                _resolve(bars[i + 1:], "short", entry, stop, entry - rr * (stop - entry), b.Index, trades)
                break
            # LONG: sweep below pre-market low, bullish close back above
            if b.low < pml and b.close > pml and b.close > b.open:
                entry = b.close + SLIP
                stop = b.low - stop_buf
                _resolve(bars[i + 1:], "long", entry, stop, entry + rr * (entry - stop), b.Index, trades)
                break
    return trades


def stats(trades, label):
    if not trades:
        print(f"  {label}: no trades")
        return
    df = pd.DataFrame(trades)
    n = len(df)
    wins, losses = df[df.net_usd > 0], df[df.net_usd <= 0]
    gp, gl = wins.net_usd.sum(), -losses.net_usd.sum()
    pf = gp / gl if gl > 0 else float("inf")
    eq = df.net_usd.cumsum()
    dd = (eq - eq.cummax()).min()
    print(f"  {label}: n={n:>4}  win%={len(wins)/n*100:4.1f}  "
          f"net=${df.net_usd.sum():>9,.0f}  PF={pf:4.2f}  "
          f"avgW=${(wins.net_usd.mean() if len(wins) else 0):>5.0f}  "
          f"avgL=${(losses.net_usd.mean() if len(losses) else 0):>5.0f}  "
          f"maxDD=${dd:>8,.0f}  exp=${df.net_usd.mean():>5.0f}/trade")


def main():
    df = load()
    print(f"NQ 5m: {df.index.min().date()} -> {df.index.max().date()}  ({len(df):,} bars)")
    print("Powell mechanical kernel = 10am-ET pre-market-sweep fade, net of costs, 1 trade/day\n")
    train, oos = df[df.index.year <= 2024], df[df.index.year >= 2025]
    for rr in (2.0, 3.0, 5.0, 7.0):
        print(f"RR 1:{rr:.0f}")
        stats(signals(train, rr), "train <=2024")
        stats(signals(oos, rr),   "OOS   >=2025")
        print()
    print("(His claims to beat: ~60-65% win @ 1:7 RR, PF 5.88, +$358/trade expectancy.)")


if __name__ == "__main__":
    main()
