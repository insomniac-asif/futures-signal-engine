"""TTrades 'Silver Bullet AM' variant — the one mechanical lever NOT in the Powell
kernel, run once for closure: anchor to the prior 9:00-10:00 ET hourly candle's
range, act ONLY in the 10:00-11:00 ET killzone, target the OPPOSITE side of that
range. Net of costs (reuses the Powell cost model), NQ, train/OOS.

Expectation (per the sweep report): the time-gate + prior-hour anchor do not lift
PF above ~1.0 net of costs. This just makes it official so the next 'Silver Bullet'
video auto-files in the graveyard.
"""
from __future__ import annotations

from analyzer import backtest_powell as bt


def signals(df, stop_buf: float = 1.0) -> list[dict]:
    trades: list[dict] = []
    for _, d in df.groupby(df.index.date):
        ph = d.between_time("09:00", "09:59")
        kz = d.between_time("10:00", "10:59")
        if len(ph) < 3 or len(kz) < 3:
            continue
        phh, phl = ph["high"].max(), ph["low"].min()
        for b in kz.itertuples():
            sig = None
            if b.high > phh and b.close < phh:          # swept prior-hour high -> short, target prior-hour low
                sig = ("short", b.close - bt.SLIP, b.high + stop_buf, phl)
            elif b.low < phl and b.close > phl:          # swept prior-hour low -> long, target prior-hour high
                sig = ("long", b.close + bt.SLIP, b.low - stop_buf, phh)
            if sig:
                side, entry, stop, target = sig
                if (side == "short" and target < entry) or (side == "long" and target > entry):
                    future = [x for x in d.itertuples() if x.Index > b.Index]
                    bt._resolve(future, side, entry, stop, target, b.Index, trades)
                break
    return trades


def main():
    df = bt.load()
    print("TTrades Silver Bullet variant — prior-9am-hour range, 10-11am ET gate, "
          "target = opposite extreme; net of costs, 1 trade/day\n")
    train, oos = df[df.index.year <= 2024], df[df.index.year >= 2025]
    bt.stats(signals(train), "train <=2024")
    bt.stats(signals(oos),   "OOS   >=2025")
    print("\n(TTrades' claim: +44.4% over 45 days / 15 discretionary replay trades.)")


if __name__ == "__main__":
    main()
