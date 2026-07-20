"""Signal explainability — WHY each signal fired and WHY runs won or died.

The engine already writes its full reasoning per signal into analytics.db
signal_log.metadata: `notes` (the human-readable case — pattern, levels, ATR
multiples, R:R, regime) and `score_breakdown` (pattern_quality, level_confluence,
volume_confirmation, context_alignment, risk_reward, mtf_confluence). Run-level
"why it died" lives in data/postmortems/*.json (diagnosis arrays).

This module just surfaces all of that: /api/explain for the UI and a compact
slice for ABL grounding. It also reports engine_status HONESTLY — if the signal
daemon hasn't logged anything in days, that gets said, not hidden.

Read-only. Explains signals, never trades.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "analytics.db"
PM_DIR = ROOT / "data" / "postmortems"
TTL = 120.0
_cache: dict = {"t": 0.0, "v": None}


def _rows(sql: str, args: tuple = ()) -> list[dict]:
    try:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        out = [dict(r) for r in con.execute(sql, args)]
        con.close()
        return out
    except Exception:
        return []


def _explain_row(r: dict) -> dict:
    meta: dict = {}
    try:
        meta = json.loads(r.get("metadata") or "{}")
    except Exception:
        pass
    return {
        "time": r.get("timestamp"),
        "sim": r.get("sim_id"),
        "instrument": r.get("instrument"),
        "setup": r.get("signal_mode"),
        "direction": r.get("direction"),
        "conviction": round(float(r.get("conviction_score") or 0), 2),
        "entry": r.get("entry_price"), "stop": r.get("stop_price"),
        "target": r.get("target_price"),
        "rr": round(float(r.get("risk_reward") or 0), 1),
        "regime": r.get("regime"), "session": r.get("session"),
        "outcome": r.get("outcome"),
        "block_reason": r.get("block_reason") or None,
        "why": meta.get("notes") or "",
        "score_breakdown": meta.get("score_breakdown") or {},
    }


def _postmortems(limit: int = 6) -> list[dict]:
    out = []
    try:
        files = sorted(PM_DIR.glob("*.json"), key=os.path.getmtime, reverse=True)[:limit]
    except Exception:
        files = []
    for f in files:
        try:
            d = json.loads(f.read_text())
            out.append({
                "sim_id": d.get("sim_id"), "run": d.get("run"),
                "profile": d.get("profile"), "died_at": d.get("died_at"),
                "death_balance": d.get("death_balance"),
                "total_pnl": d.get("total_pnl"),
                "wins": d.get("wins"), "losses": d.get("losses"),
                "win_rate": d.get("win_rate"),
                "diagnosis": d.get("diagnosis") or [],
            })
        except Exception:
            continue
    return out


def _engine_status(last_ts: str | None) -> dict:
    """Honest dormancy check — no last signal in 24h means the engine isn't running."""
    days = None
    if last_ts:
        try:
            dt = datetime.fromisoformat(last_ts)
            days = round((datetime.now(timezone.utc) - dt).total_seconds() / 86400, 1)
        except Exception:
            pass
    dormant = days is None or days > 1.0
    return {
        "last_signal": last_ts, "days_since_last_signal": days, "dormant": dormant,
        "summary": (f"ENGINE DORMANT — no signal logged in {days} days "
                    f"(last: {last_ts}). The signal daemon is not running; "
                    "everything below is historical." if dormant
                    else "engine live — signals flowing"),
    }


def build() -> dict:
    now = time.time()
    if _cache["v"] is not None and now - _cache["t"] < TTL:
        return _cache["v"]

    entered = [_explain_row(r) for r in _rows(
        "SELECT * FROM signal_log WHERE outcome='entered' ORDER BY id DESC LIMIT 25")]
    blocked = [_explain_row(r) for r in _rows(
        "SELECT * FROM signal_log WHERE outcome='blocked' AND block_reason!='' "
        "ORDER BY id DESC LIMIT 10")]
    last = _rows("SELECT MAX(timestamp) AS t FROM signal_log")
    last_ts = (last[0].get("t") if last else None)

    out = {
        "engine_status": _engine_status(last_ts),
        "entered": entered,            # the 'why picked' for every trade actually taken
        "recent_blocked": blocked,     # what the engine refused and why
        "postmortems": _postmortems(),  # why dead runs died (diagnosis arrays)
        "note": "why = the engine's own notes at signal time (pattern, levels, R:R, "
                "regime); score_breakdown = the conviction components; postmortems = "
                "run-level cause of death.",
    }
    _cache["t"], _cache["v"] = now, out
    return out


def chat_slice() -> dict:
    """Compact version for ABL grounding."""
    ex = build()
    return {
        "engine_status": ex["engine_status"],
        "recent_entered_signals": [
            {k: s.get(k) for k in ("time", "instrument", "setup", "direction",
                                   "conviction", "rr", "regime", "outcome", "why")}
            for s in ex["entered"][:8]],
        "recent_blocked": [
            {k: s.get(k) for k in ("time", "instrument", "setup", "block_reason")}
            for s in ex["recent_blocked"][:5]],
        "run_postmortems": [
            {k: p.get(k) for k in ("sim_id", "died_at", "total_pnl", "win_rate", "diagnosis")}
            for p in ex["postmortems"][:4]],
    }
