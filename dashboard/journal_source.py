#!/usr/bin/env python3
"""Futures journal source — feeds dashboard/journal.py (shared core).
OPEN events from data/instrument_states.json live positions; CLOSE events from
analytics.project_trades. Observational only — reads state, never trades."""
from __future__ import annotations

import json
import sqlite3
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dashboard import journal

ROOT = Path(__file__).resolve().parent.parent
STATES = ROOT / "data" / "instrument_states.json"
ANALYTICS = ROOT / "data" / "analytics.db"
VOL = ROOT / "data" / "ttm_vol_forecast.json"

BASE = {"MES": "ES", "MNQ": "NQ", "MGC": "GC", "ES": "ES", "NQ": "NQ", "GC": "GC"}


def _key(sim_id, instrument, direction, entry_price) -> str:
    return f"fut|{sim_id}|{instrument}|{direction}|{float(entry_price):g}"


def _live_bars(symbol: str):
    """Recent 1m bars from our own /api/live (relay or yfinance fallback).
    Fail-soft: charts are optional, journaling never blocks on this."""
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:8090/api/live?symbol={BASE.get(symbol, symbol)}", timeout=6) as r:
            d = json.load(r)
        return [{"t": b["time"], "price": b["close"]} for b in (d.get("bars") or [])]
    except Exception:
        return None


def _vol_line(symbol: str):
    try:
        d = json.loads(VOL.read_text())
        s = d.get(BASE.get(symbol, symbol)) or {}
        if s:
            best = s.get("har") or s.get("HAR") or s.get("garch") or s.get("ttm")
            return f"{best}" if best else None
    except Exception:
        pass
    return None


def _open_from_position(inst: dict) -> int:
    p = inst.get("position") or {}
    if not p:
        return 0
    sym = p.get("instrument") or inst.get("instrument")
    k = _key(p["sim_id"], sym, p["direction"], p["entry_price"])
    evidence = {
        "strategy": p.get("setup_name"),
        "conviction": round(p["conviction"], 3) if isinstance(p.get("conviction"), float) else p.get("conviction"),
        "risk_reward": p.get("risk_reward"),
        "qty": p.get("qty"),
        "tp_ladder": " / ".join(f"{p[x]:g}" for x in ("tp1_price", "tp2_price", "tp3_price")
                                if isinstance(p.get(x), (int, float))),
        "vol_forecast": _vol_line(sym),
        "engine_state": inst.get("state"),
    }
    return 1 if journal.open_entry({
        "key": k, "kind": "trade",
        "label": f"{p.get('setup_name') or 'trade'} {sym} {p['direction']}",
        "symbol": sym, "direction": p["direction"],
        "opened_at": p.get("entry_time"),
        "entry": p.get("entry_price"), "stop": p.get("stop_price"),
        "target": p.get("target_price"),
        "evidence": evidence,
        "setup_desc": (p.get("notes") or inst.get("explanation") or "")[:600],
        "chart": {"mode": "price", "series": _live_bars(sym)},
    }) else 0


def _close_from_trades():
    con = sqlite3.connect(ANALYTICS)
    con.row_factory = sqlite3.Row
    since = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    rows = con.execute(
        "SELECT * FROM project_trades WHERE status='closed' AND timestamp > ? "
        "ORDER BY id ASC", (since,)).fetchall()
    con.close()
    n_open, n_close = 0, 0
    for r in rows:
        d = dict(r)
        try:
            meta = json.loads(d.get("metadata") or "{}")
        except Exception:
            meta = {}
        k = _key(d["sim_id"], d["instrument"], d["direction"], d["entry_price"])
        eid = journal._eid(k)
        if journal.get_entry(eid) is None:
            # trade was never journaled at open (pre-journal or missed poll) —
            # backfill an honest open from the close row, clearly labeled
            journal.open_entry({
                "key": k, "kind": "trade",
                "label": f"{d.get('strategy') or 'trade'} {d['instrument']} {d['direction']}",
                "symbol": d["instrument"], "direction": d["direction"],
                "opened_at": d["timestamp"],
                "entry": d.get("entry_price"),
                "evidence": {"strategy": d.get("strategy"), "sim_id": d.get("sim_id"),
                             "size": d.get("size"),
                             "conviction": meta.get("conviction"),
                             "note": "backfilled at close — open-time chart/levels not captured"},
                "setup_desc": f"{d.get('strategy')} ({d.get('sim_id')}) — journal began after this trade opened.",
            })
            n_open += 1
        what = f"exit: {meta.get('exit_reason', 'closed')}"
        if meta.get("mfe_pct") is not None and meta.get("mae_pct") is not None:
            what += f"; MFE {meta['mfe_pct']*100:+.2f}% / MAE {meta['mae_pct']*100:+.2f}%"
        # live feed only holds recent bars — only chart closes from the last 24h
        ts = journal._parse_ts(d["timestamp"])
        recent = bool(ts and ts >= datetime.now(timezone.utc) - timedelta(hours=24))
        closed = journal.close_entry(k, {
            "closed_at": d["timestamp"], "exit_price": d.get("exit_price"),
            "pnl": d.get("pnl"),
            "outcome": "win" if (d.get("pnl") or 0) > 0 else "loss",
            "what_happened": what,
            "lesson_extra": (f"Exit reason '{meta.get('exit_reason')}'." if meta.get("exit_reason") else None),
            "chart": {"mode": "price", "series": _live_bars(d["instrument"]) if recent else None},
        })
        if closed:
            n_close += 1
    return n_open, n_close


def sync():
    """Called (throttled) by GET /api/journal. Never raises past the router."""
    opened = closed = backfilled = 0
    try:
        states = json.loads(STATES.read_text())
        for inst in states.get("instruments", []):
            if inst.get("position"):
                opened += _open_from_position(inst)
    except Exception as e:
        return {"error": f"states: {e}"}
    try:
        backfilled, closed = _close_from_trades()
    except Exception as e:
        return {"opened": opened, "error": f"trades: {e}"}
    return {"opened": opened, "closed": closed, "backfilled_opens": backfilled}
