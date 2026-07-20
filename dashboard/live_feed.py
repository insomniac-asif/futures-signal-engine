"""Tradovate live 1m feed bridge for the futures dashboard.

Pulls the broker-grade live series from the price-verify daemon (:7995),
which the Tampermonkey relay feeds from the open Tradovate tab. Falls back
to yfinance (~10 min delayed) when the relay is quiet so the chart never
goes blank. Read-only; never trades.
"""
from __future__ import annotations

import json
import statistics
import time
import urllib.request

VERIFY = "http://127.0.0.1:7995"
SYMS = ("ES", "NQ", "GC")
LIVE_MAX_AGE_S = 180          # relay older than this -> treat as offline


def _get(path: str, timeout: float = 2.5):
    req = urllib.request.Request(VERIFY + path, headers={"User-Agent": "futures-dash"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get_live(symbol: str) -> dict:
    """Live price + 1m OHLC bars + feed-verification stats for one symbol."""
    symbol = symbol.upper()
    out: dict = {"symbol": symbol, "source": "none", "live": None,
                 "bars": [], "verify": None}
    try:
        price = _get("/price").get(symbol)
        bars = _get(f"/bars?sym={symbol}&n=240").get("bars", [])
        if price is not None and price.get("age_s", 1e9) <= LIVE_MAX_AGE_S and bars:
            out.update(source="tradovate", live=price,
                       bars=[{"time": b["t"], "open": b["o"], "high": b["h"],
                              "low": b["l"], "close": b["c"]} for b in bars])
    except Exception:
        pass
    if out["source"] == "tradovate":
        try:  # backfill older minutes from yfinance so the session is continuous
            from core.data_service import fetch_live_bars
            df = fetch_live_bars(symbol, interval="1m", period="1d")
            have = {b["time"] for b in out["bars"]}
            fill = [{"time": int(ts.timestamp()),
                     "open": round(float(r["open"]), 2),
                     "high": round(float(r["high"]), 2),
                     "low": round(float(r["low"]), 2),
                     "close": round(float(r["close"]), 2)}
                    for ts, r in df.iterrows() if int(ts.timestamp()) not in have]
            if fill:
                out["bars"] = sorted(fill + out["bars"], key=lambda b: b["time"])[-420:]
                out["source"] = "tradovate+backfill"
        except Exception:
            pass
    try:  # verification verdict regardless of source
        st = _get("/status")["syms"].get(symbol, {})
        out["verify"] = {"verdict": st.get("verdict"),
                         "accuracy": st.get("accuracy"),
                         "engine_delay_min": (st.get("engine") or {}).get("delay_min")}
    except Exception:
        pass
    if out["source"] == "none":  # relay quiet -> delayed yfinance so chart still works
        try:
            from core.data_service import fetch_live_bars
            df = fetch_live_bars(symbol, interval="1m", period="1d")
            if not df.empty:
                df = df.tail(240)
                out["bars"] = [{"time": int(ts.timestamp()),
                                "open": round(float(r["open"]), 2),
                                "high": round(float(r["high"]), 2),
                                "low": round(float(r["low"]), 2),
                                "close": round(float(r["close"]), 2)}
                               for ts, r in df.iterrows()]
                out["source"] = "yfinance-delayed"
                out["live"] = {"price": out["bars"][-1]["close"],
                               "age_s": round(time.time() - out["bars"][-1]["time"] - 60)}
        except Exception:
            pass
    return out


def _patterns(bars: list[dict]) -> str:
    """Tiny pattern read over the last hour of 1m closes — for ABL grounding."""
    closes = [b["close"] for b in bars]
    if len(closes) < 16:
        return "warming up"
    px = closes[-1]
    bits = []
    for lbl, n in (("15m", 15), ("60m", 60)):
        if len(closes) > n:
            chg = (px - closes[-n - 1]) / closes[-n - 1] * 100
            bits.append(f"{lbl} {chg:+.2f}%")
    run = 1
    while run < len(closes) - 1 and (closes[-run - 1] - closes[-run - 2]) * (closes[-1] - closes[-2]) > 0:
        run += 1
    if run >= 3:
        bits.append(f"{run}-bar {'up' if closes[-1] > closes[-2] else 'down'} run")
    rng = [b["high"] - b["low"] for b in bars[-60:]]
    if len(rng) >= 20:
        med = statistics.median(rng[:-5]) or 0
        recent5 = statistics.mean(rng[-5:])
        if med and recent5 > 2 * med:
            bits.append("vol expanding")
    hi, lo = max(b["high"] for b in bars), min(b["low"] for b in bars)
    if hi > lo:
        bits.append(f"at {((px - lo) / (hi - lo)) * 100:.0f}% of 4h range")
    return ", ".join(bits)


def chat_line() -> str:
    """One compact live-tape line per symbol for ABL chat grounding."""
    parts = []
    for sym in SYMS:
        try:
            d = get_live(sym)
            if not d["bars"]:
                continue
            tag = "LIVE broker feed" if d["source"] == "tradovate" else "delayed ~10m"
            v = d.get("verify") or {}
            acc = v.get("accuracy") or {}
            vtxt = f", feed {acc['within_thresh_pct']:.0f}% verified over {acc['n']}m" if acc else ""
            parts.append(f"{sym} {d['live']['price']} ({tag}{vtxt}): {_patterns(d['bars'])}")
        except Exception:
            continue
    return " | ".join(parts)
