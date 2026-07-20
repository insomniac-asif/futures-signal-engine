"""Unified strategy re-verification scoreboard (#70) — futures + options.

One view of every strategy across BOTH trading systems with a status
(CERTIFIED / IN-SAMPLE / LEAKAGE-SUSPECT / MARGINAL / PENDING / DECERTIFIED /
NO-TRADES) and the evidence behind it: backtest PF/WR/trades, certification-gate
verdicts, and the live forward record the reset sims are accumulating right now.

CERTIFIED is reserved for OUT-OF-SAMPLE (walk-forward) evidence. In-sample /
combined runs can describe a strategy but never certify it — and a PF that is
implausibly high over a real sample is the leakage signature, not an edge.

Read-only and observational — this module never enables, disables, sizes or
places anything. The certification gates in each project remain the only
authority; the scoreboard just reports what they and the data say.

Shared-core pattern (like journal.py / mirofish.py): identical copies live in
~/futures/dashboard/ and ~/options/dashboard/; both read both project trees
by absolute path, so each dashboard serves the same unified picture.
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

FUTURES = Path.home() / "futures"
OPTIONS = Path.home() / "options"

# Mirrors scripts.recertify in options — one bar for both systems.
CRITERIA = {"min_trades": 20, "pf_cert": 1.2, "wr_cert": 0.3}

_cache: tuple[float, dict] | None = None
CACHE_TTL = 120.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _verdict(trades: int, pf: float | None, wr: float | None,
             is_oos: bool = True) -> tuple[str, list[str]]:
    """Apply the shared certification bar to a (trades, PF, WR) record.

    `is_oos` flags whether the evidence is out-of-sample (walk-forward / live
    forward) — the default. Pass is_oos=False for in-sample/combined backtest
    rows: they can never be CERTIFIED (the leakage trap), only IN-SAMPLE.
    """
    if not trades:
        return "NO-TRADES", ["no trades in evidence window"]
    if trades < CRITERIA["min_trades"]:
        return "PENDING", [f"only {trades} trades < {CRITERIA['min_trades']} needed"]
    # An implausibly high PF over a real sample is the leakage signature, not an
    # edge — never let it flow through to CERTIFIED.
    if pf is not None and pf > 5.0:
        return "LEAKAGE-SUSPECT", [f"PF {pf:.2f} > 5 over n={trades} — leakage signature, not a real edge"]
    reasons = []
    if pf is not None and pf < 1.0:
        reasons.append(f"PF {pf:.2f} < 1.0 (loses money)")
    if wr is not None and wr < CRITERIA["wr_cert"]:
        reasons.append(f"WR {wr:.0%} < {CRITERIA['wr_cert']:.0%}")
    if reasons and (pf is None or pf < 1.0):
        return "DECERTIFIED", reasons
    if pf is not None and pf >= CRITERIA["pf_cert"] and (wr or 0) >= CRITERIA["wr_cert"]:
        if not is_oos:
            return "IN-SAMPLE", [f"PF {pf:.2f}/WR {wr:.0%} but in-sample only — not out-of-sample evidence"]
        return "CERTIFIED", [f"PF {pf:.2f} ≥ {CRITERIA['pf_cert']}, WR {wr:.0%}, n={trades} (OOS)"]
    return "MARGINAL", reasons or [f"PF {pf:.2f} in [1.0, {CRITERIA['pf_cert']}) — edge unproven"]


def _live_record(trade_log: list[dict], key: str = "signal_mode") -> dict[str, dict]:
    """Aggregate a sim trade_log into per-strategy forward records."""
    rec: dict[str, dict] = {}
    for t in trade_log or []:
        mode = t.get(key) or "UNKNOWN"
        pnl = next((t[k] for k in ("pnl", "realized_pnl_dollars", "realized_pnl",
                                   "pnl_dollars") if t.get(k) is not None), None)
        if pnl is None:  # open trade — count exposure, not outcome
            continue
        r = rec.setdefault(mode, {"trades": 0, "wins": 0, "gross_win": 0.0,
                                  "gross_loss": 0.0, "pnl": 0.0})
        r["trades"] += 1
        r["pnl"] += float(pnl)
        if pnl > 0:
            r["wins"] += 1
            r["gross_win"] += float(pnl)
        else:
            r["gross_loss"] += abs(float(pnl))
    for r in rec.values():
        r["win_rate"] = round(r["wins"] / r["trades"], 4) if r["trades"] else None
        r["pf"] = (round(r["gross_win"] / r["gross_loss"], 3)
                   if r["gross_loss"] > 0 else (None if not r["gross_win"] else 99.0))
        r["pnl"] = round(r["pnl"], 2)
        del r["gross_win"], r["gross_loss"]
    return rec


def _futures_rows() -> dict:
    """Futures: latest universal backtest + SIM_EVAL forward record.

    The run's out-of-sample flag is carried into _verdict so in-sample/combined
    runs are labelled IN-SAMPLE, never CERTIFIED.
    """
    out = {"strategies": [], "evidence_run": None, "live_since": None, "error": None}
    try:
        db = sqlite3.connect(str(FUTURES / "data" / "backtest_results.db"))
        # newest run that actually covered the strategy universe (>=5 rows)
        run = db.execute(
            """SELECT s.run_id, r.run_timestamp, COALESCE(r.is_walk_forward, 0)
               FROM backtest_summary s
               JOIN backtest_runs r ON r.run_id = s.run_id
               GROUP BY s.run_id HAVING COUNT(*) >= 5
               ORDER BY r.run_timestamp DESC LIMIT 1""").fetchone()
        if not run:
            out["error"] = "no universal backtest run found"
            return out
        run_is_oos = bool(run[2])
        out["evidence_run"] = {"run_id": run[0], "at": run[1], "out_of_sample": run_is_oos}
        rows = db.execute(
            """SELECT strategy, SUM(total_trades),
                      SUM(total_trades * win_rate),
                      SUM(total_trades * profit_factor),
                      AVG(sharpe), SUM(expectancy * total_trades), MAX(max_drawdown)
               FROM backtest_summary WHERE run_id = ?
               GROUP BY strategy ORDER BY strategy""", (run[0],)).fetchall()
        db.close()
    except Exception as e:
        out["error"] = f"backtest db unreadable: {type(e).__name__}"
        return out

    live = {}
    try:  # forward record from the unified eval account, keyed by signal_mode
        sim = json.loads((FUTURES / "data" / "sims" / "SIM_EVAL.json").read_text())
        live = _live_record(sim.get("trade_log") or [])
        out["live_since"] = sim.get("last_reset_time") or sim.get("created_at")
    except Exception:
        pass

    seen = set()
    for (name, n, wr_w, pf_w, sharpe, expect_w, dd) in rows:
        n = int(n or 0)
        wr = round(wr_w / n, 4) if n else None
        pf = round(pf_w / n, 3) if n else None
        status, reasons = _verdict(n, pf, wr, is_oos=run_is_oos)
        seen.add(name)
        out["strategies"].append({
            "system": "futures", "name": name, "status": status, "reasons": reasons,
            "backtest": {"trades": n, "win_rate": wr, "profit_factor": pf,
                         "sharpe": round(sharpe, 3) if sharpe is not None else None,
                         "max_drawdown": round(dd, 2) if dd is not None else None},
            "walk_forward": None,  # no WF runs in the clean re-run yet
            "live": live.get(name),
        })
    # live-only modes (the engine trades setups beyond the backtest set) —
    # they appear with no backtest evidence and are judged on forward record
    for mode, rec in live.items():
        if mode in seen or mode == "UNKNOWN":
            continue
        status, reasons = _verdict(rec["trades"], rec.get("pf"), rec.get("win_rate"))
        reasons = ["no clean-backtest evidence (live-only setup)"] + reasons
        out["strategies"].append({
            "system": "futures", "name": mode, "status": status, "reasons": reasons,
            "backtest": None, "walk_forward": None, "live": rec,
        })
    return out


def _options_rows() -> dict:
    """Options: certification gate verdicts + per-sim forward record."""
    out = {"strategies": [], "evidence_run": None, "live_since": None, "error": None}
    try:
        cert = json.loads((OPTIONS / "backtest" / "certification.json").read_text())
        out["evidence_run"] = {"run_id": "recertify", "at": cert.get("generated_at")}
    except Exception as e:
        out["error"] = f"certification.json unreadable: {type(e).__name__}"
        return out
    for s in cert.get("strategies") or []:
        sim_id = s.get("sim_id")
        live = None
        try:
            sim = json.loads((OPTIONS / "data" / "sims" / f"{sim_id}.json").read_text())
            rec = _live_record(sim.get("trade_log") or [])
            # one sim = one strategy: collapse to a single record
            if rec:
                agg = {"trades": 0, "wins": 0, "pnl": 0.0}
                for r in rec.values():
                    agg["trades"] += r["trades"]
                    agg["wins"] += r["wins"]
                    agg["pnl"] += r["pnl"]
                agg["win_rate"] = (round(agg["wins"] / agg["trades"], 4)
                                   if agg["trades"] else None)
                live = agg
            if out["live_since"] is None:
                out["live_since"] = sim.get("created_at")
        except Exception:
            pass
        out["strategies"].append({
            "system": "options", "name": s.get("signal_mode") or sim_id,
            "sim_id": sim_id,
            "status": s.get("verdict") or "PENDING",
            "reasons": s.get("reasons") or [],
            "backtest": {"trades": s.get("trades"), "win_rate": s.get("win_rate"),
                         "profit_factor": s.get("profit_factor"),
                         "max_drawdown": s.get("max_drawdown_pct")},
            "walk_forward": None,
            "live": live,
        })
    return out


def build(force: bool = False) -> dict:
    """The unified scoreboard. Cached briefly; cheap to serve."""
    global _cache
    if _cache and not force and time.time() - _cache[0] < CACHE_TTL:
        return _cache[1]
    fut, opt = _futures_rows(), _options_rows()
    counts: dict[str, int] = {}
    for s in fut["strategies"] + opt["strategies"]:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    out = {
        "generated_at": _now(),
        "criteria": CRITERIA,
        "counts": counts,
        "systems": {"futures": fut, "options": opt},
        "note": ("Observational only — the scoreboard never enables, disables, "
                 "sizes or trades anything. Certification gates per project are "
                 "the authority; statuses change only when they re-run."),
    }
    _cache = (time.time(), out)
    return out


def grounding_text() -> str:
    """One compact paragraph for ABL chat grounding."""
    try:
        d = build()
        f = d["systems"]["futures"]["strategies"]
        o = d["systems"]["options"]["strategies"]
        if not f and not o:
            return ""

        def _summ(rows, label):
            if not rows:
                return f"{label}: no evidence yet"
            cert = [s for s in rows if s["status"] == "CERTIFIED"]
            dead = [s for s in rows if s["status"] == "DECERTIFIED"]
            scored = [s for s in rows if (s["backtest"] or {}).get("profit_factor")]
            best = max(scored, key=lambda s: s["backtest"]["profit_factor"]) if scored else None
            txt = (f"{label}: {len(cert)}/{len(rows)} certified, "
                   f"{len(dead)} decertified")
            if best:
                txt += (f"; best {best['name']} PF "
                        f"{best['backtest']['profit_factor']:.2f} "
                        f"(n={best['backtest']['trades']})")
            lv = [s for s in rows if s.get("live") and s["live"].get("trades")]
            if lv:
                lt = sum(s["live"]["trades"] for s in lv)
                txt += f"; forward re-verification: {lt} live sim trades so far"
            else:
                txt += "; forward re-verification just started (0 live trades)"
            return txt

        return ("STRATEGY RE-VERIFICATION SCOREBOARD (both systems, criteria "
                f"PF≥{CRITERIA['pf_cert']} WR≥{CRITERIA['wr_cert']:.0%} "
                f"n≥{CRITERIA['min_trades']}): "
                + _summ(f, "futures") + " | " + _summ(o, "options")
                + ". CERTIFIED requires out-of-sample (walk-forward) evidence; "
                  "in-sample/combined runs are labelled IN-SAMPLE and an "
                  "implausibly high PF is flagged LEAKAGE-SUSPECT, never certified. "
                  "Every strategy must also re-prove itself forward on live sims. "
                  "The scoreboard is observational only — it never trades or "
                  "changes what runs.")
    except Exception:
        return ""


def make_router():
    """app.include_router(scoreboard.make_router())"""
    from fastapi import APIRouter

    r = APIRouter()

    @r.get("/api/scoreboard")
    def api_scoreboard(force: bool = False):
        return build(force=force)

    return r
