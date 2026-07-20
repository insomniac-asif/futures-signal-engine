#!/usr/bin/env python3
"""Trade journal engine — shared core, copied into each project's dashboard/
(same pattern as mirofish.py). Observational only: it never sizes, blocks, or
places trades.

Every trade/pick/sim-trade gets a journal entry:
  OPEN  — chart PNG (entry/stop/target drawn on real price context), every
          signal/feature value, and a deterministic, evidence-cited thesis
          ("why this should work") built ONLY from real engine fields.
  CLOSE — post-mortem chart with the realized path, a claims audit (which
          thesis assumptions held / broke, measured), honest outcome, and a
          "what to learn" lesson appended to a lessons ledger.

The project-specific part lives in dashboard/journal_source.py (one per
project) which yields normalized open/close events; this file is identical
across futures / options / polymarket.

Storage: <project>/data/journal/
  index.json            — id -> summary (status, symbol, pnl, ts) for listing
  <id>.json             — full entry
  <id>_open.png/_close.png — rendered charts
  lessons.json          — append-only lesson ledger (ABL grounding reads this)
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent          # project root
JDIR = ROOT / "data" / "journal"
JDIR.mkdir(parents=True, exist_ok=True)
INDEX = JDIR / "index.json"
LESSONS = JDIR / "lessons.json"
PROJECT = ROOT.name  # futures | options | polymarket

_lock = threading.Lock()

# ── glass theme to match the dashboards ─────────────────────────────────────
BG, PANEL, FG, SUB = "#0a0e1a", "#11182b", "#dfe7ff", "#8fa0c5"
CYAN, GOLD, RED, GREEN = "#53d8ff", "#ffd166", "#ff6b6b", "#3ddc97"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _eid(key: str) -> str:
    return hashlib.sha1(f"{PROJECT}|{key}".encode()).hexdigest()[:12]


def _read(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def _write(p: Path, obj) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(p)


# ── chart rendering ──────────────────────────────────────────────────────────
def _style(ax, title):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=SUB, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#22304f")
    ax.set_title(title, color=FG, fontsize=10, loc="left")
    ax.grid(color="#1a2440", lw=0.5, alpha=0.6)


def _parse_ts(v):
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v, tz=timezone.utc)
    s = str(v).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def render_price_chart(out: Path, *, title, series, entry=None, stop=None,
                       target=None, entry_time=None, exit_price=None,
                       exit_time=None, pnl=None, direction=None):
    """series: list of {t, price} (or {t,o,h,l,c} -> uses c). Lines for
    entry/stop/target, shaded risk (entry<->stop) and reward (entry<->target)
    zones, markers for entry/exit, P&L annotation on close charts."""
    pts = [( _parse_ts(b.get("t") or b.get("time") or b.get("ts")),
             float(b.get("price", b.get("c", b.get("close", 0)))) )
           for b in (series or [])]
    pts = [(t, p) for t, p in pts if t and p]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=110)
    fig.patch.set_facecolor(BG)
    _style(ax, title)
    if pts:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=CYAN, lw=1.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=timezone.utc))
        fig.autofmt_xdate()
    if entry is not None and stop is not None:
        ax.axhspan(min(entry, stop), max(entry, stop), color=RED, alpha=0.10)
    if entry is not None and target is not None:
        ax.axhspan(min(entry, target), max(entry, target), color=GREEN, alpha=0.08)
    for val, col, lab in ((entry, FG, "entry"), (stop, RED, "stop"), (target, GREEN, "target")):
        if val is not None:
            ax.axhline(val, color=col, lw=1, ls="--", alpha=0.9)
            ax.annotate(f"{lab} {val:g}", xy=(0.995, val), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", color=col, fontsize=8)
    et = _parse_ts(entry_time) if entry_time else None
    if et and entry is not None:
        ax.plot([et], [entry], marker="^" if direction != "SHORT" else "v",
                color=GOLD, markersize=9, zorder=5)
    xt = _parse_ts(exit_time) if exit_time else None
    if xt and exit_price is not None:
        ax.plot([xt], [exit_price], marker="x", color=RED if (pnl or 0) < 0 else GREEN,
                markersize=10, mew=2.5, zorder=5)
    if pnl is not None:
        ax.annotate(f"P&L {pnl:+,.2f}", xy=(0.01, 0.95), xycoords="axes fraction",
                    color=GREEN if pnl >= 0 else RED, fontsize=11, fontweight="bold", va="top")
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def render_prob_chart(out: Path, *, title, series, model_prob=None,
                      market_prob=None, result=None, pnl=None):
    """Polymarket-style: market prob over time vs our model prob line."""
    pts = [(_parse_ts(b.get("t") or b.get("ts")), float(b.get("price", b.get("prob", 0))))
           for b in (series or [])]
    pts = [(t, p) for t, p in pts if t]
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=110)
    fig.patch.set_facecolor(BG)
    _style(ax, title)
    ax.set_ylim(0, 1)
    if pts:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=CYAN, lw=1.3, label="market prob")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=timezone.utc))
        fig.autofmt_xdate()
    if market_prob is not None and not pts:
        ax.axhline(market_prob, color=CYAN, lw=1.2, label=f"market {market_prob:.2f}")
    if model_prob is not None:
        ax.axhline(model_prob, color=GOLD, lw=1.4, ls="--", label=f"model {model_prob:.2f}")
    if result:
        ax.annotate(f"result: {result}" + (f"  P&L {pnl:+,.2f}" if pnl is not None else ""),
                    xy=(0.01, 0.95), xycoords="axes fraction", fontsize=11, fontweight="bold",
                    color=GREEN if str(result).lower() in ("win", "won", "true") else RED, va="top")
    ax.legend(loc="lower right", fontsize=8, facecolor=PANEL, labelcolor=FG, edgecolor="#22304f")
    fig.tight_layout()
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


# ── thesis / post-mortem (deterministic — only real engine fields) ──────────
def _fmt_facts(facts: dict) -> str:
    return "\n".join(f"  • {k}: {v}" for k, v in facts.items() if v not in (None, "", []))


def build_thesis(ev: dict) -> dict:
    """ev = normalized open event. Returns {text, claims[]} where every line is
    backed by a real field; claims are auditable statements checked at close."""
    facts = ev.get("evidence") or {}
    claims = list(ev.get("claims") or [])
    rr = None
    e, s, t = ev.get("entry"), ev.get("stop"), ev.get("target")
    if all(isinstance(x, (int, float)) for x in (e, s, t)) and e != s:
        rr = round(abs(t - e) / abs(e - s), 2)
        claims.append({"claim": f"reward:risk {rr}:1 — target is reachable before stop",
                       "check": "target_before_stop"})
    if ev.get("stop") is not None:
        claims.append({"claim": f"risk is capped at the stop ({ev['stop']:g})",
                       "check": "stop_respected"})
    text = (
        f"WHY THIS SHOULD WORK — {ev.get('label') or ev.get('kind')}\n"
        f"{ev.get('setup_desc', '').strip()}\n\n"
        f"EVIDENCE (real engine values at open):\n{_fmt_facts(facts)}\n"
        + (f"\nPLAN: entry {e:g}" + (f", stop {s:g}" if s is not None else "")
           + (f", target {t:g}" if t is not None else "")
           + (f"  (R:R {rr}:1)" if rr else "") + "\n" if e is not None else "")
        + "\nEvery number above comes from the engine at decision time — nothing retro-fitted."
    )
    return {"text": text, "claims": claims, "rr": rr}


def build_postmortem(entry: dict, close: dict) -> dict:
    """Audits the open-time claims against what actually happened."""
    pnl = close.get("pnl")
    won = close.get("outcome", "").lower() in ("win", "won") or (pnl is not None and pnl > 0)
    audit = []
    for c in (entry.get("thesis", {}).get("claims") or []):
        chk, held, why = c.get("check"), None, ""
        if chk == "stop_respected" and close.get("exit_price") is not None and entry.get("entry") is not None:
            stop, entry_p, exitp = entry.get("stop"), entry["entry"], close["exit_price"]
            if stop is not None:
                slip = (stop - exitp) if entry.get("direction") != "SHORT" else (exitp - stop)
                held = slip <= abs(entry_p) * 0.002 + 1e-9 if not won else True
                why = "exit at/above plan" if held else f"exited beyond stop by {abs(slip):g}"
        elif chk == "target_before_stop":
            held = bool(won)
            why = "target side paid" if won else "stop side hit first"
        elif chk in close.get("claims_held", {}):
            held = bool(close["claims_held"][chk])
            why = close.get("claims_why", {}).get(chk, "")
        audit.append({"claim": c["claim"], "held": held, "why": why})
    broke = [a for a in audit if a["held"] is False]
    held_n = sum(1 for a in audit if a["held"])
    if won and not broke:
        lesson = "Thesis validated end-to-end — the edge showed up as planned. Replicate, don't oversize."
    elif won and broke:
        lesson = ("Won despite broken assumption(s): " + "; ".join(a["claim"] for a in broke)
                  + ". Lucky win — do NOT count this as evidence the setup works.")
    elif not won and broke:
        lesson = ("Loss traced to: " + "; ".join(f"{a['claim']} ({a['why']})" for a in broke)
                  + ". Tighten that condition before the next instance.")
    else:
        lesson = ("Loss with all assumptions intact — variance, not process error. "
                  + ("The stop did its job; " if entry.get("stop") is not None else "")
                  + "no change warranted on one instance.")
    extra = close.get("lesson_extra")
    if extra:
        lesson += " " + str(extra)
    text = (
        f"POST-MORTEM — {'WIN' if won else 'LOSS'}"
        + (f"  P&L {pnl:+,.2f}" if pnl is not None else "") + "\n"
        + f"What happened: {close.get('what_happened', 'closed')}\n\n"
        + "CLAIMS AUDIT:\n"
        + "\n".join(f"  [{'HELD' if a['held'] else ('BROKE' if a['held'] is False else '??')}] "
                    f"{a['claim']}" + (f" — {a['why']}" if a["why"] else "") for a in audit)
        + f"\n  ({held_n}/{len(audit)} claims held)\n\nLESSON: {lesson}"
    )
    return {"text": text, "claims_audit": audit, "lesson": lesson, "won": won}


# ── lifecycle ────────────────────────────────────────────────────────────────
def open_entry(ev: dict) -> dict | None:
    """ev: {key, kind, label, symbol, direction, opened_at, entry, stop,
    target, evidence{}, claims[], setup_desc, chart{mode, series, ...}}.
    Idempotent on key."""
    eid = _eid(ev["key"])
    with _lock:
        idx = _read(INDEX, {})
        if eid in idx:
            return None
        entry = {
            "id": eid, "key": ev["key"], "project": PROJECT, "status": "open",
            "kind": ev.get("kind", "trade"), "label": ev.get("label"),
            "symbol": ev.get("symbol"), "direction": ev.get("direction"),
            "opened_at": ev.get("opened_at") or _now(),
            "entry": ev.get("entry"), "stop": ev.get("stop"), "target": ev.get("target"),
            "evidence": ev.get("evidence") or {},
            "thesis": build_thesis(ev),
            "charts": {},
        }
        ch = ev.get("chart") or {}
        try:
            png = JDIR / f"{eid}_open.png"
            if ch.get("mode") == "prob":
                render_prob_chart(png, title=f"{entry['label'] or entry['symbol']} — open",
                                  series=ch.get("series"), model_prob=ch.get("model_prob"),
                                  market_prob=ch.get("market_prob"))
            else:
                # chart dict may override plan levels (e.g. options: plan is in
                # premium space but the chart shows the underlying — pass
                # entry/stop/target keys, None = draw no line)
                render_price_chart(png, title=f"{entry['symbol'] or ''} {entry['direction'] or ''} — open",
                                   series=ch.get("series"),
                                   entry=ch["entry"] if "entry" in ch else entry["entry"],
                                   stop=ch["stop"] if "stop" in ch else entry["stop"],
                                   target=ch["target"] if "target" in ch else entry["target"],
                                   entry_time=entry["opened_at"], direction=entry["direction"])
            entry["charts"]["open"] = png.name
        except Exception as e:  # chart failure must never block journaling
            entry["charts"]["open_error"] = str(e)
        _write(JDIR / f"{eid}.json", entry)
        idx[eid] = {"key": ev["key"], "status": "open", "kind": entry["kind"],
                    "symbol": entry["symbol"], "label": entry["label"],
                    "opened_at": entry["opened_at"]}
        _write(INDEX, idx)
        return entry


def close_entry(key: str, close: dict) -> dict | None:
    """close: {closed_at, exit_price, pnl, outcome, what_happened, chart{...},
    claims_held{}, claims_why{}, lesson_extra}. Idempotent: skips if closed."""
    eid = _eid(key)
    with _lock:
        f = JDIR / f"{eid}.json"
        entry = _read(f, None)
        if not entry or entry.get("status") == "closed":
            return None
        entry["status"] = "closed"
        entry["closed_at"] = close.get("closed_at") or _now()
        entry["exit_price"] = close.get("exit_price")
        entry["pnl"] = close.get("pnl")
        entry["outcome"] = close.get("outcome")
        pm = build_postmortem(entry, close)
        entry["postmortem"] = pm
        ch = close.get("chart") or {}
        try:
            png = JDIR / f"{eid}_close.png"
            if ch.get("mode") == "prob":
                render_prob_chart(png, title=f"{entry['label'] or entry['symbol']} — closed",
                                  series=ch.get("series"), model_prob=ch.get("model_prob"),
                                  market_prob=ch.get("market_prob"),
                                  result=close.get("outcome"), pnl=close.get("pnl"))
            else:
                # same override semantics as open_entry (premium vs underlying)
                render_price_chart(png, title=f"{entry['symbol'] or ''} {entry['direction'] or ''} — closed",
                                   series=ch.get("series"),
                                   entry=ch["entry"] if "entry" in ch else entry["entry"],
                                   stop=ch["stop"] if "stop" in ch else entry["stop"],
                                   target=ch["target"] if "target" in ch else entry["target"],
                                   entry_time=entry["opened_at"],
                                   exit_price=ch["exit_price"] if "exit_price" in ch else close.get("exit_price"),
                                   exit_time=entry["closed_at"], pnl=close.get("pnl"),
                                   direction=entry["direction"])
            entry["charts"]["close"] = png.name
        except Exception as e:
            entry["charts"]["close_error"] = str(e)
        _write(f, entry)
        idx = _read(INDEX, {})
        idx[eid] = {**idx.get(eid, {}), "status": "closed", "outcome": entry.get("outcome"),
                    "pnl": entry.get("pnl"), "closed_at": entry["closed_at"],
                    "key": key, "symbol": entry.get("symbol"), "label": entry.get("label"),
                    "kind": entry.get("kind"), "opened_at": entry.get("opened_at")}
        _write(INDEX, idx)
        lessons = _read(LESSONS, [])
        lessons.append({"ts": entry["closed_at"], "project": PROJECT, "id": eid,
                        "label": entry.get("label"), "symbol": entry.get("symbol"),
                        "won": pm["won"], "pnl": entry.get("pnl"), "lesson": pm["lesson"]})
        _write(LESSONS, lessons[-500:])
        return entry


# ── query API (dashboards + ABL grounding) ───────────────────────────────────
def list_entries(limit: int = 100, status: str | None = None) -> list[dict]:
    idx = _read(INDEX, {})
    rows = [{"id": k, **v} for k, v in idx.items()]
    if status:
        rows = [r for r in rows if r.get("status") == status]
    rows.sort(key=lambda r: r.get("closed_at") or r.get("opened_at") or "", reverse=True)
    return rows[:limit]


def get_entry(eid: str) -> dict | None:
    return _read(JDIR / f"{eid}.json", None)


def recent_lessons(limit: int = 12) -> list[dict]:
    return _read(LESSONS, [])[-limit:][::-1]


def grounding_text(limit: int = 6) -> str:
    """Compact block for ABL chat grounding."""
    rows = list_entries(limit=limit)
    if not rows:
        return ""
    lines = [f"TRADE JOURNAL ({PROJECT}) — newest first, honest record:"]
    for r in rows:
        e = get_entry(r["id"]) or {}
        if r.get("status") == "closed":
            lines.append(f"- {r.get('label') or r.get('symbol')} [{r.get('outcome')}"
                         + (f" {r.get('pnl'):+,.2f}" if isinstance(r.get("pnl"), (int, float)) else "")
                         + f"] lesson: {(e.get('postmortem') or {}).get('lesson', '')[:140]}")
        else:
            ev = e.get("evidence") or {}
            top = "; ".join(f"{k}={v}" for k, v in list(ev.items())[:3])
            lines.append(f"- {r.get('label') or r.get('symbol')} [OPEN since {r.get('opened_at')}] {top}")
    return "\n".join(lines)


# ── FastAPI router factory ───────────────────────────────────────────────────
_last_sync = [0.0]


def make_router(sync_fn=None, min_sync_gap: float = 60.0):
    """app.include_router(journal.make_router(journal_source.sync)).
    sync_fn() scans the project's trade source and calls open_entry/close_entry;
    it is throttled and exceptions are surfaced in the payload, never raised."""
    from fastapi import APIRouter
    from fastapi.responses import FileResponse

    r = APIRouter()

    def _maybe_sync():
        if not sync_fn:
            return None
        now = time.time()
        if now - _last_sync[0] < min_sync_gap:
            return None
        _last_sync[0] = now
        try:
            return sync_fn()
        except Exception as e:
            return {"sync_error": str(e)}

    @r.get("/api/journal")
    def api_list(limit: int = 100, status: str | None = None):
        info = _maybe_sync()
        return {"project": PROJECT, "entries": list_entries(limit, status),
                "lessons": recent_lessons(8), "sync": info,
                "note": "observational journal — never trades"}

    @r.get("/api/journal/{eid}")
    def api_get(eid: str):
        e = get_entry(eid)
        return e or {"error": "not found"}

    @r.get("/journal/img/{name}")
    def api_img(name: str):
        p = (JDIR / os.path.basename(name)).resolve()
        if p.parent != JDIR.resolve() or not p.exists():
            return {"error": "not found"}
        return FileResponse(str(p), media_type="image/png")

    return r
