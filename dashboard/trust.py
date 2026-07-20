"""Unified trust ledger — grades the soft signal layers against what the
market actually did, so the dashboard (and ABL) can say how much each layer
has EARNED trust instead of asserting it.

Layers graded:
  mood     : FinBERT aggregate news mood (|mood| >= 0.15 = a directional call)
             vs the benchmark's next-trading-day close-to-close move.
  vol      : macro event-day tag (CPI/FOMC) predicting elevated realized vol
             vs the trailing-20-day median absolute daily move.
  insider  : (options only) EDGAR insider_buying flag vs 21-trading-day
             return relative to SPY (did the flagged name beat the index?).

A nightly poke (GET /api/trust?record=1, pm2 cron) snapshots today's signals
into data/trust_ledger.json and grades every past entry whose horizon has
closed. Plain GET /api/trust returns rolling hit-rates. Shared file: copied
as-is to futures + options; the project is detected from the install path.

Analysis only — trust scores inform, never trade.
"""
from __future__ import annotations

import csv
import json
import logging
import statistics
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
_PROJECT = _ROOT.name if _ROOT.name in ("futures", "options") else "options"
_LEDGER = _ROOT / "data" / "trust_ledger.json"
_LOCK = threading.Lock()
_MOOD_BAND = 0.15      # |mood| below this = no directional call
_INSIDER_DAYS = 21     # trading days ≈ 30 calendar


# ── benchmark daily closes ──────────────────────────────────────────────────
_px_cache: dict = {"t": 0.0, "v": None}


def _daily_closes() -> dict[str, float]:
    """date(YYYY-MM-DD) -> benchmark close. ES for futures, SPY for options."""
    import time as _t
    if _px_cache["v"] is not None and _t.time() - _px_cache["t"] < 1800:
        return _px_cache["v"]
    closes: dict[str, float] = {}
    try:
        if _PROJECT == "futures":
            from core.data_service import fetch_live_bars
            df = fetch_live_bars("ES", interval="1d", period="3mo")
            for ts, row in df.iterrows():
                closes[str(ts)[:10]] = float(row.get("close", 0))
        else:
            closes = _csv_daily_closes("spy")
    except Exception:
        log.warning("trust: benchmark closes unavailable", exc_info=True)
    if closes:
        _px_cache["t"], _px_cache["v"] = _t.time(), closes
    return closes


def _csv_daily_closes(sym: str) -> dict[str, float]:
    closes: dict[str, float] = {}
    p = _ROOT / "data" / f"{sym.lower()}_1m.csv"
    if not p.exists():
        return closes
    with open(p) as fh:
        for row in csv.reader(fh):
            if row and row[0] != "timestamp":
                closes[row[0][:10]] = float(row[4])
    return closes


def _next_day_pct(closes: dict, day: str):
    days = sorted(closes)
    base = max((d for d in days if d <= day), default=None)
    nxt = min((d for d in days if d > day), default=None)
    if base is None or nxt is None:
        return None
    return (closes[nxt] - closes[base]) / closes[base] * 100


def _day_abs_move(closes: dict, day: str):
    """|close-to-close %| on `day`, and the trailing-20-day median |move|."""
    days = sorted(closes)
    if day not in closes:
        return None, None
    i = days.index(day)
    if i < 21:
        return None, None
    pcts = [abs((closes[days[j]] - closes[days[j - 1]]) / closes[days[j - 1]] * 100)
            for j in range(i - 20, i + 1)]
    return pcts[-1], statistics.median(pcts[:-1])


# ── ledger io ───────────────────────────────────────────────────────────────
def _load() -> dict:
    try:
        return json.loads(_LEDGER.read_text()) if _LEDGER.exists() else {}
    except Exception:
        return {}


def _save(ledger: dict) -> None:
    _LEDGER.write_text(json.dumps(ledger, indent=1, sort_keys=True))


# ── snapshot today's signals ────────────────────────────────────────────────
def _snapshot(ledger: dict) -> None:
    today = date.today().isoformat()
    entry = ledger.get(today, {})
    try:
        from dashboard import sentiment as _sent
        data = _sent.build()
        topics = [t for t in data.get("topics", []) if t.get("scored")]
        if topics:
            tot = sum(t["scored"] for t in topics)
            entry["mood"] = round(sum(t["sentiment"] * t["scored"] for t in topics) / tot, 3)
            entry["scored"] = tot
    except Exception:
        log.warning("trust: sentiment snapshot failed", exc_info=True)
    try:
        from dashboard.macro import get_macro_summary
        m = get_macro_summary()
        entry["regime"] = m.get("rate_regime")
        entry["event"] = ("FOMC" if today in m.get("fomc_dates", []) else
                          "CPI" if today in m.get("cpi_dates", []) else None)
    except Exception:
        log.warning("trust: macro snapshot failed", exc_info=True)
    if _PROJECT == "options":
        try:
            from dashboard import insiders as _ins
            flags = [s["symbol"] for s in _ins.build().get("symbols", [])
                     if s.get("flag") == "insider_buying"]
            entry["insider_buys"] = flags
        except Exception:
            log.warning("trust: insider snapshot failed", exc_info=True)
    ledger[today] = entry


# ── grade past entries ──────────────────────────────────────────────────────
def _grade(ledger: dict) -> None:
    closes = _daily_closes()
    if not closes:
        return
    for day, e in ledger.items():
        g = e.setdefault("grades", {})
        # mood vs next-day benchmark move
        if "mood" not in g and e.get("mood") is not None:
            pct = _next_day_pct(closes, day)
            if pct is not None:
                if abs(e["mood"]) < _MOOD_BAND:
                    g["mood"] = None        # no call made — excluded from rate
                else:
                    g["mood"] = int((e["mood"] > 0) == (pct > 0))
                g["next_day_pct"] = round(pct, 3)
        # event-day vol vs trailing median
        if "vol" not in g and e.get("event"):
            mv, med = _day_abs_move(closes, day)
            if mv is not None:
                g["vol"] = int(mv >= med)
                g["day_abs_move"] = round(mv, 3)
        # insider buys vs SPY over 21 trading days (options only)
        if _PROJECT == "options" and e.get("insider_buys") and "insider" not in g:
            days = sorted(closes)
            if day in closes and days.index(days[-1]) - days.index(day) >= _INSIDER_DAYS:
                end = days[days.index(day) + _INSIDER_DAYS]
                bench = (closes[end] - closes[day]) / closes[day]
                res = {}
                for sym in e["insider_buys"]:
                    sc = _csv_daily_closes(sym)
                    if day in sc and end in sc:
                        res[sym] = int((sc[end] - sc[day]) / sc[day] > bench)
                if res:
                    g["insider"] = res


def _journal_claims():
    """#71 — journal claims-audit outcomes as a trust layer.

    Every closed journal entry (dashboard/journal.py) audited its open-time
    thesis claims against what actually happened. Aggregating those audits
    grades the ENGINE'S OWN reasoning the same way mood/vol/insider grade the
    soft signal layers: how often do its stated assumptions actually hold?
    Observational only — informs, never trades.
    """
    jdir = _ROOT / "data" / "journal"
    idx_p = jdir / "index.json"
    if not idx_p.exists():
        return None
    try:
        idx = json.loads(idx_p.read_text())
    except Exception:
        return None
    per_check: dict[str, dict] = {}
    outcomes = {"validated": 0, "lucky_win": 0, "process_loss": 0, "variance_loss": 0}
    audited = 0
    for eid, summ in idx.items():
        if (summ or {}).get("status") != "closed":
            continue
        try:
            entry = json.loads((jdir / f"{eid}.json").read_text())
        except Exception:
            continue
        pm = entry.get("postmortem") or {}
        audit = pm.get("claims_audit") or []
        if not audit:
            continue
        audited += 1
        # claims_audit is built in thesis-claims order; recover the check key
        checks = [c.get("check") or "other" for c in
                  (entry.get("thesis", {}).get("claims") or [])]
        for i, a in enumerate(audit):
            if a.get("held") is None:      # unmeasurable — excluded from rates
                continue
            chk = checks[i] if i < len(checks) else "other"
            r = per_check.setdefault(chk, {"held": 0, "n": 0})
            r["n"] += 1
            r["held"] += int(bool(a["held"]))
        won = bool(pm.get("won"))
        broke = any(a.get("held") is False for a in audit)
        outcomes["validated" if won and not broke else
                 "lucky_win" if won else
                 "process_loss" if broke else "variance_loss"] += 1
    if not audited:
        return None
    for r in per_check.values():
        r["rate"] = round(r["held"] / r["n"], 3) if r["n"] else None
    return {"entries_audited": audited, "claims": per_check, "outcomes": outcomes}


def _ttm_scoreboard():
    """Rolling live scoreboard from the TTM vol sidecar (#57), if present.
    The file only exists on futures; options/polymarket return None."""
    try:
        p = _ROOT / "data" / "ttm_vol_forecast.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return {"live_scoreboard": d.get("live_scoreboard"),
                "backtest_verdict": d.get("backtest_verdict"),
                "updated_at": d.get("updated_at")}
    except Exception:
        return None


# ── public api ──────────────────────────────────────────────────────────────
def build(record: bool = False) -> dict:
    with _LOCK:
        ledger = _load()
        if record:
            _snapshot(ledger)
            _grade(ledger)
            _save(ledger)
    days = sorted(ledger)
    recent = days[-30:]

    def rate(vals):
        vals = [v for v in vals if v is not None]
        return {"hits": sum(vals), "n": len(vals),
                "rate": round(sum(vals) / len(vals), 3) if vals else None}

    mood_all = rate([ledger[d].get("grades", {}).get("mood") for d in days])
    mood_30 = rate([ledger[d].get("grades", {}).get("mood") for d in recent])
    vol_all = rate([ledger[d].get("grades", {}).get("vol") for d in days])
    ins_vals = [v for d in days for v in (ledger[d].get("grades", {}).get("insider") or {}).values()]
    ins_all = rate(ins_vals)

    today = date.today().isoformat()
    note_bits = []
    if mood_all["n"]:
        note_bits.append(f"news mood called next-day direction {mood_all['rate']:.0%} ({mood_all['n']} calls)")
    if vol_all["n"]:
        note_bits.append(f"event days saw above-median vol {vol_all['rate']:.0%} ({vol_all['n']} days)")
    if _PROJECT == "options" and ins_all["n"]:
        note_bits.append(f"insider-buy names beat SPY over 30d {ins_all['rate']:.0%} ({ins_all['n']} flags)")
    jc = _journal_claims()
    if jc:
        held = sum(r["held"] for r in jc["claims"].values())
        n = sum(r["n"] for r in jc["claims"].values())
        o = jc["outcomes"]
        bits = f"journal claims audit: {held}/{n} thesis claims held across {jc['entries_audited']} closed trades"
        if o["lucky_win"]:
            bits += f", {o['lucky_win']} lucky win(s) (won on broken assumptions — not evidence the setup works)"
        if o["process_loss"]:
            bits += f", {o['process_loss']} loss(es) traced to a broken claim"
        note_bits.append(bits)
    note = ("Trust ledger: " + "; ".join(note_bits) + ".") if note_bits else \
        "Trust ledger: collecting — no graded history yet. Treat soft signals as context, not edge."

    return {
        "project": _PROJECT,
        "days_tracked": len(days),
        "today": ledger.get(today),
        "mood": {"all": mood_all, "last30": mood_30, "band": _MOOD_BAND},
        "event_vol": {"all": vol_all},
        "insider": ({"all": ins_all, "horizon_days": _INSIDER_DAYS} if _PROJECT == "options" else None),
        "journal_claims": jc,
        "vol_forecast": _ttm_scoreboard(),
        "note": note,
    }
