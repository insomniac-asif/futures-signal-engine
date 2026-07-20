"""FastAPI dashboard for the futures sim system.

Serves the static frontend and provides REST endpoints for:
- Sim state (load from JSON files)
- Trade history (aggregate from sim JSONs)
- Market data (via yfinance through data_service)
- Analytics (from SQLite analytics.db)
- Cross-project ingest API (mirrors QQQBot)
- System health

Run with:
    uvicorn dashboard.app:app --host 0.0.0.0 --port 8090
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path so core/simulation imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Load env ──────────────────────────────────────────────────────────
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DASHBOARD_API_KEY = os.getenv("DASHBOARD_API_KEY", "")

# ── Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIMS_DIR = PROJECT_ROOT / "data" / "sims"
HEARTBEAT_PATH = PROJECT_ROOT / "data" / "heartbeat.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"
SIM_CONFIG_PATH = PROJECT_ROOT / "simulation" / "sim_config.yaml"

# ── Logging ───────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("dashboard")

# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Futures Sim Dashboard",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (JS, CSS)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# React build (dashboard/web) — the current dashboard. Legacy vanilla SPA stays at /legacy.
WEB_DIR = Path(__file__).resolve().parent / "web"
if (WEB_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(WEB_DIR / "assets")), name="assets")


@app.get("/api/futures_paper")
def futures_paper():
    """Forward paper-trade ledger for the validated ORB/NQ + OR_FAILURE/NQ edges
    (scripts/paper_harness.py -> data/paper_ledger.db). Read-only, PAPER only —
    surfaced so the forward record is visible as it accrues. Never live."""
    import sqlite3
    db = PROJECT_ROOT / "data" / "paper_ledger.db"
    if not db.exists():
        return {"trades": [], "count": 0,
                "note": "no paper trades yet — harness logs daily after the close"}
    try:
        con = sqlite3.connect(str(db))
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute(
            "select * from paper_trades order by date desc limit 200")]
        con.close()
        return {"trades": rows, "count": len(rows)}
    except Exception as e:
        return {"trades": [], "count": 0, "error": str(e)}

# Space-background assets (Three.js + planet textures) + request-time injector
from dashboard import spacebg_inject

# ── trade journal (#66/#67) — observational only, never trades ──────────────
try:
    from dashboard import journal as _journal
    from dashboard import journal_source as _journal_source
    app.include_router(_journal.make_router(_journal_source.sync))
except Exception as _je:  # journal must never take the dashboard down
    print(f"[journal] disabled: {_je}")

# ── strategy re-verification scoreboard (#70) — observational only ──────────
try:
    from dashboard import scoreboard as _scoreboard
    app.include_router(_scoreboard.make_router())
except Exception as _se:  # scoreboard must never take the dashboard down
    print(f"[scoreboard] disabled: {_se}")
_SPACEBG_DIR = Path(__file__).resolve().parent / "spacebg"
if _SPACEBG_DIR.is_dir():
    app.mount("/spacebg", StaticFiles(directory=str(_SPACEBG_DIR)), name="spacebg")

# ── Startup timestamp ─────────────────────────────────────────────────
_STARTED_AT = datetime.now(timezone.utc).isoformat()

# ── Response cache for expensive endpoints (Step 3 optimization) ─────
_response_cache: dict[str, tuple[float, Any]] = {}


def _cached(key: str, ttl: float = 60.0):
    """Get cached response or None if expired."""
    entry = _response_cache.get(key)
    if entry and (time.time() - entry[0]) < ttl:
        return entry[1]
    return None


def _set_cache(key: str, data: Any) -> Any:
    """Store response in cache and return it."""
    _response_cache[key] = (time.time(), data)
    return data


# ═══════════════════════════════════════════════════════════════════════
#  Helper utilities
# ═══════════════════════════════════════════════════════════════════════

def _load_sim_json(sim_id: str) -> dict[str, Any]:
    """Load a single sim JSON file. Raises HTTPException if not found."""
    path = SIMS_DIR / f"{sim_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Sim {sim_id} not found")
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        raise HTTPException(status_code=500, detail=f"Error reading {sim_id}: {e}")


def _load_all_sim_jsons() -> list[dict[str, Any]]:
    """Load all SIM*.json files from the sims directory."""
    sims = []
    if not SIMS_DIR.exists():
        return sims
    for path in sorted(SIMS_DIR.glob("SIM*.json")):
        try:
            data = json.loads(path.read_text())
            sims.append(data)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load %s: %s", path.name, e)
    return sims


def _get_latest_price(instrument: str) -> float | None:
    """Fetch current price for an instrument (cached briefly)."""
    try:
        from core.data_service import get_latest_price
        return get_latest_price(instrument)
    except Exception:
        return None


def _enrich_open_trade(trade: dict) -> dict:
    """Add live price, uPnL, and hold duration to an open trade dict."""
    instrument = trade.get("instrument", "")
    entry = trade.get("entry_price", 0)
    qty = trade.get("qty", 1)
    pv = trade.get("point_value", 5.0)
    direction = trade.get("direction", "")

    current_price = _get_latest_price(instrument)
    upnl = 0.0
    if current_price is not None and entry > 0:
        if direction == "LONG":
            upnl = (current_price - entry) * qty * pv
        else:
            upnl = (entry - current_price) * qty * pv

    # Hold duration
    hold_str = ""
    entry_time = trade.get("entry_time", "")
    if entry_time:
        try:
            from datetime import datetime
            from zoneinfo import ZoneInfo
            et = datetime.fromisoformat(entry_time)
            now = datetime.now(ZoneInfo("US/Eastern"))
            delta = now - et
            hours, rem = divmod(int(delta.total_seconds()), 3600)
            minutes = rem // 60
            hold_str = f"{hours}h {minutes}m" if hours else f"{minutes}m"
        except Exception:
            pass

    # Effective stop (breakeven after TP1)
    effective_stop = entry if trade.get("breakeven_stop") else trade.get("stop_price")

    return {
        "trade_id": trade.get("trade_id", ""),
        "instrument": instrument,
        "direction": direction,
        "entry_price": entry,
        "current_price": current_price,
        "stop_price": trade.get("stop_price"),
        "effective_stop": effective_stop,
        "target_price": trade.get("target_price"),
        "tp1_price": trade.get("tp1_price"),
        "tp2_price": trade.get("tp2_price"),
        "tp3_price": trade.get("tp3_price"),
        "tp1_hit": trade.get("tp1_hit"),
        "tp2_hit": trade.get("tp2_hit"),
        "breakeven_stop": trade.get("breakeven_stop", False),
        "qty": qty,
        "upnl": round(upnl, 2),
        "conviction_score": trade.get("conviction_score"),
        "risk_reward": trade.get("risk_reward"),
        "signal_mode": trade.get("signal_mode", ""),
        "notes": trade.get("notes", ""),
        "entry_time": entry_time,
        "hold_duration": hold_str,
        "mae_pct": trade.get("mae_pct", 0),
        "mfe_pct": trade.get("mfe_pct", 0),
        "mae": trade.get("mae", 0),
        "mfe": trade.get("mfe", 0),
        "sim_id": trade.get("sim_id", trade.get("trade_id", "")[:5]),
        "risk_dollars": trade.get("risk_dollars"),
    }


def _compute_upnl(open_trades: list[dict]) -> float:
    """Compute total unrealized P&L across open trades using live prices."""
    total = 0.0
    for trade in open_trades:
        price = _get_latest_price(trade.get("instrument", ""))
        if price is None:
            continue
        entry = trade.get("entry_price", 0)
        qty = trade.get("qty", 1)
        pv = trade.get("point_value", 5.0)
        if trade.get("direction") == "LONG":
            total += (price - entry) * qty * pv
        else:
            total += (entry - price) * qty * pv
    return round(total, 2)


def _sim_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Build a dashboard summary dict from raw sim JSON data."""
    profile = data.get("profile_snapshot", {})
    balance = data.get("balance", 50000)
    balance_start = profile.get("balance_start", 50000)
    peak = data.get("peak_balance", balance_start)
    trade_log = data.get("trade_log", [])
    open_trades = data.get("open_trades", [])

    pnl = round(balance - balance_start, 2)
    pnl_pct = round(pnl / balance_start, 4) if balance_start > 0 else 0.0
    drawdown = round(peak - balance, 2)
    drawdown_pct = round(drawdown / peak, 4) if peak > 0 else 0.0

    # Unrealized P&L from open positions
    upnl = _compute_upnl(open_trades) if open_trades else 0.0
    equity = round(balance + upnl, 2)

    # Win rate
    closed = [t for t in trade_log if t.get("realized_pnl_dollars") is not None]
    wins = [t for t in closed if t["realized_pnl_dollars"] > 0]
    win_rate = round(len(wins) / len(closed), 4) if closed else 0.0

    # Run history
    run_history = data.get("run_history", [])

    return {
        "sim_id": data.get("sim_id", ""),
        "name": profile.get("name", data.get("sim_id", "")),
        "instrument": profile.get("instrument", ""),
        "signal_mode": profile.get("signal_mode", ""),
        "balance": balance,
        "equity": equity,
        "upnl": upnl,
        "pnl": pnl,
        "pnl_pct": pnl_pct,
        "drawdown": drawdown,
        "drawdown_pct": drawdown_pct,
        "peak_balance": peak,
        "win_rate": win_rate,
        "total_trades": len(trade_log),
        "open_trades": len(open_trades),
        "open_positions": [_enrich_open_trade(t) for t in open_trades],
        "is_dead": data.get("is_dead", False),
        "death_time": data.get("death_time"),
        "consecutive_losses": data.get("consecutive_losses", 0),
        "daily_loss": data.get("daily_loss", 0),
        "horizon": profile.get("horizon", "intraday"),
        "last_updated": data.get("last_updated_at", ""),
        "current_run": data.get("reset_count", 0) + 1,
        "total_deaths": len(run_history),
        "last_death_reason": run_history[-1].get("diagnosis", []) if run_history else [],
    }


def _get_analytics_db():
    """Lazily import and instantiate AnalyticsDB."""
    try:
        from core.analytics_db import AnalyticsDB
        return AnalyticsDB()
    except Exception as e:
        logger.error("Failed to initialize AnalyticsDB: %s", e)
        raise HTTPException(status_code=500, detail=f"Analytics DB unavailable: {e}")


def _load_heartbeat() -> dict[str, Any]:
    """Load heartbeat.json if it exists."""
    if HEARTBEAT_PATH.exists():
        try:
            return json.loads(HEARTBEAT_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return {"alive": False, "last_beat": None}


def _load_sim_config() -> dict[str, Any]:
    """Load sim_config.yaml."""
    if not SIM_CONFIG_PATH.exists():
        return {}
    try:
        import yaml
        return yaml.safe_load(SIM_CONFIG_PATH.read_text()) or {}
    except Exception as e:
        logger.warning("Failed to load sim_config.yaml: %s", e)
        return {}


def _require_api_key(request: Request) -> None:
    """Validate X-API-Key header matches DASHBOARD_API_KEY."""
    if not DASHBOARD_API_KEY:
        raise HTTPException(status_code=500, detail="DASHBOARD_API_KEY not configured on server")
    key = request.headers.get("X-API-Key", "")
    if key != DASHBOARD_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ═══════════════════════════════════════════════════════════════════════
#  Signal Validation
# ═══════════════════════════════════════════════════════════════════════

def _is_signal_valid(decision: dict, live_prices: dict[str, float]) -> tuple[bool, str]:
    """Check if a brain decision is still actionable at the current live price.

    Returns (is_valid, reason).
    """
    instrument = decision.get("instrument", "")
    direction = decision.get("direction", "")
    entry = decision.get("entry_price", 0)
    stop = decision.get("stop_price", 0)
    target = decision.get("target_price", 0)

    live = live_prices.get(instrument)
    if live is None or live <= 0 or entry <= 0:
        return False, "No live price"

    if direction == "LONG":
        if live <= stop:
            return False, "Price below stop"
        if live >= target:
            return False, "Price past target"
    elif direction == "SHORT":
        if live >= stop:
            return False, "Price above stop"
        if live <= target:
            return False, "Price past target"

    # Entry divergence check
    max_div = 0.002  # 0.2% — ~$13 ES, ~$50 NQ, ~$10 GC
    if abs(live - entry) / live > max_div:
        return False, f"Entry {entry:.2f} too far from {live:.2f}"

    return True, "Valid"


def _validate_trade_now_instrument(
    inst: dict, generated_at: str | None = None
) -> None:
    """Validate a TRADE_NOW instrument against its live price and signal age.

    Mutates *inst* in place: if the signal is stale or the price has moved
    past stop/target/entry-threshold, the state is downgraded to WATCHING
    and headline/explanation are updated with the reason.

    This is called from the /api/instruments endpoint *after* prices have
    been refreshed so ``inst["current_price"]`` reflects the latest quote.

    Args:
        inst: A single instrument dict from ``instrument_states.json``.
        generated_at: ISO-8601 timestamp of when the states file was written.
            Used for signal age checks when the trade_plan has no timestamp.
    """
    state = inst.get("state", "")
    trade_plan = inst.get("trade_plan")
    if state != "TRADE_NOW" or not trade_plan:
        return

    current_price = inst.get("current_price")
    if current_price is None or current_price <= 0:
        _downgrade_to_watching(inst, "Signal expired — no live price available")
        return

    direction = trade_plan.get("direction", "")
    entry = trade_plan.get("entry_price", 0)
    stop = trade_plan.get("stop_price", 0)
    target = trade_plan.get("target_price", 0)

    if not direction or entry <= 0 or stop <= 0 or target <= 0:
        _downgrade_to_watching(inst, "Signal expired — incomplete trade plan")
        return

    # ── Stop / target check ──────────────────────────────────────────
    if direction == "LONG":
        if current_price <= stop:
            _downgrade_to_watching(
                inst,
                f"Signal expired — price ({current_price:.2f}) fell below stop ({stop:.2f})",
            )
            return
        if current_price >= target:
            _downgrade_to_watching(
                inst,
                f"Signal expired — price ({current_price:.2f}) already past target ({target:.2f})",
            )
            return
    elif direction == "SHORT":
        if current_price >= stop:
            _downgrade_to_watching(
                inst,
                f"Signal expired — price ({current_price:.2f}) rose above stop ({stop:.2f})",
            )
            return
        if current_price <= target:
            _downgrade_to_watching(
                inst,
                f"Signal expired — price ({current_price:.2f}) already past target ({target:.2f})",
            )
            return

    # ── Entry proximity check (0.3%) ─────────────────────────────────
    max_entry_divergence = 0.003  # 0.3%
    if entry > 0 and abs(current_price - entry) / entry > max_entry_divergence:
        _downgrade_to_watching(
            inst,
            f"Signal expired — price ({current_price:.2f}) moved too far from entry ({entry:.2f})",
        )
        return

    # ── Signal age check (15 minutes) ────────────────────────────────
    signal_ts = trade_plan.get("timestamp") or trade_plan.get("signal_time") or generated_at
    if signal_ts:
        try:
            from datetime import timezone as _tz

            ts_dt = datetime.fromisoformat(signal_ts)
            # Make offset-aware if naive
            if ts_dt.tzinfo is None:
                ts_dt = ts_dt.replace(tzinfo=_tz.utc)
            age_seconds = (datetime.now(_tz.utc) - ts_dt).total_seconds()
            if age_seconds > 900:  # 15 minutes
                mins = int(age_seconds // 60)
                _downgrade_to_watching(
                    inst,
                    f"Signal expired — generated {mins} minutes ago (limit: 15 min)",
                )
                return
        except (ValueError, TypeError):
            pass  # unparseable timestamp — skip age check rather than block


def _downgrade_to_watching(inst: dict, reason: str) -> None:
    """Downgrade an instrument from TRADE_NOW to WATCHING with a reason."""
    inst["state"] = "WATCHING"
    inst["headline"] = reason
    inst["explanation"] = (
        f"{reason}. The system will generate a new signal when conditions "
        "are favorable again. No action needed."
    )
    inst["action"] = "Wait for a fresh signal."
    inst["trade_plan"] = None


# ═══════════════════════════════════════════════════════════════════════
#  Eval Config
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/eval-config")
async def get_eval_config():
    """Return the active eval mode configuration for the dashboard banner."""
    try:
        from src.signals.eval_filter import get_eval_filter
        ef = get_eval_filter()
        return JSONResponse(content=ef.summary())
    except Exception as e:
        logger.exception("Error loading eval config")
        return JSONResponse(content={"enabled": False, "error": str(e)})


@app.get("/api/go_live_gate")
async def go_live_gate():
    """Hard go-live gate status (paper -> real-money brake). Read-only.

    Surfaces, per strategy (signal_mode), whether forward N>=100 AND
    reset_count==0 AND forward PF>=1.3 all hold (and the master switch is on).
    Fail-safe: any error reports the gate as engaged (real money blocked).
    """
    try:
        import glob as _glob
        from src.risk.go_live_gate import gate_status_summary
        strategies: dict[str, dict] = {}
        for f in _glob.glob(str(PROJECT_ROOT / "data" / "sims" / "SIM*.json")):
            try:
                d = json.loads(Path(f).read_text())
            except Exception:
                continue
            mode = (d.get("profile_snapshot") or {}).get("signal_mode") or d.get("sim_id") or f
            log = d.get("trade_log") or []
            wins = sum(t.get("pnl", 0) for t in log if t.get("pnl", 0) > 0)
            losses = -sum(t.get("pnl", 0) for t in log if t.get("pnl", 0) < 0)
            pf = (wins / losses) if losses > 0 else (None if wins == 0 else float("inf"))
            agg = strategies.setdefault(mode, {"forward_trades": 0, "reset_count": 0, "forward_pf": pf})
            agg["forward_trades"] += len(log)
            # worst-case reset across sims for this strategy (fail-safe = highest)
            agg["reset_count"] = max(agg["reset_count"], int(d.get("reset_count", 0) or 0))
            agg["forward_pf"] = pf
        return JSONResponse(content=gate_status_summary(strategies))
    except Exception as e:
        logger.exception("go_live_gate status failed")
        return JSONResponse(content={
            "real_money_enabled": False,
            "error": str(e),
            "note": "go-live gate status unavailable — real money BLOCKED (fail-safe).",
        })


# ═══════════════════════════════════════════════════════════════════════
#  Static + Root
# ═══════════════════════════════════════════════════════════════════════

@app.get("/")
async def root(request: Request):
    """Serve the React app (falls back to legacy if not built).
    #16 clarity variations: ?ui=a / ?ui=b to preview, ?ui=off to clear —
    the choice persists via cookie so it sticks across reloads."""
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    # ?ui= wins; else the sticky cookie; else None (no injection, no cookie ops)
    ui = request.query_params.get("ui")
    if ui is None:
        ui = request.cookies.get("abl_ui")
    return spacebg_inject.render(
        index_path,
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
        ui=ui,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Instrument Status — the main dashboard view
# ═══════════════════════════════════════════════════════════════════════

INSTRUMENT_STATES_PATH = PROJECT_ROOT / "data" / "instrument_states.json"


@app.get("/api/instruments")
async def get_instrument_states():
    """Per-instrument state (ES, NQ, GC) with plain English for the dashboard.

    Returns one of 5 states per instrument: WATCHING, SETTING_UP,
    TRADE_NOW, IN_TRADE, or DONE — with full explanations a non-trader
    can understand and act on.
    """
    try:
        if INSTRUMENT_STATES_PATH.exists():
            data = json.loads(INSTRUMENT_STATES_PATH.read_text())

            # Normalize old format (plain list) to new dict shape
            if isinstance(data, list):
                data = {"instruments": data, "brain": {}, "brain_decisions": []}

            # Live price override: ensure header prices always come directly
            # from the real-time data pipeline (`get_latest_price_with_time`).
            try:
                from core.data_service import get_latest_price_with_time

                instruments = data.get("instruments", [])
                for inst in instruments:
                    symbol = inst.get("instrument")
                    if not symbol:
                        continue

                    price, ts = get_latest_price_with_time(symbol)
                    if price is not None:
                        inst["current_price"] = float(price)
                    if ts is not None:
                        inst["price_time"] = ts
            except Exception:
                # If live price enrichment fails for any reason, fall back to
                # whatever is in `instrument_states.json` so the endpoint
                # still responds.
                pass

            # ── Validate TRADE_NOW signals against live price + age ───
            # A TRADE_NOW card can be stale if price moved past stop/target,
            # entry drifted too far, or the signal is older than 15 minutes.
            generated_at = data.get("generated_at")
            for inst in data.get("instruments", []):
                _validate_trade_now_instrument(inst, generated_at)

            return JSONResponse(content=data)

        return JSONResponse(content={"instruments": [], "brain": {}, "brain_decisions": []})
    except Exception as e:
        logger.exception("Error in /api/instruments")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Market Context — aggregated context panel for dashboard
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/market-context")
async def get_market_context():
    """Aggregated market context for the dashboard Market Context panel.

    Returns GARCH regime, session info, upcoming events, brain memory combos,
    today's stats, and payout progress. Cached for 60 seconds.
    """
    cached = _cached("market_context", ttl=60.0)
    if cached is not None:
        return JSONResponse(content=cached)

    ctx: dict[str, Any] = {}

    # ── GARCH Regime ─────────────────────────────────────────────
    try:
        from analysis.garch_model import GARCHModel
        garch = GARCHModel.load("ES")
        ctx["garch_regime"] = garch.current_regime if hasattr(garch, "current_regime") else "NORMAL"
        ctx["garch_size_mult"] = garch.position_size_mult if hasattr(garch, "position_size_mult") else 1.0
    except Exception:
        ctx["garch_regime"] = "NORMAL"
        ctx["garch_size_mult"] = 1.0

    # ── Session / Killzone / Enrichment from instrument_states ───
    try:
        if INSTRUMENT_STATES_PATH.exists():
            states_data = json.loads(INSTRUMENT_STATES_PATH.read_text())
            enrichment = states_data.get("enrichment", {})
            es_enrich = enrichment.get("ES", {})
            ctx["session"] = es_enrich.get("session", "")
            ctx["killzone"] = es_enrich.get("killzone", "NONE")
            ctx["in_killzone"] = es_enrich.get("in_killzone", False)

            # Brain analysis (HMM regime, bias)
            brain_analysis = states_data.get("brain_analysis", {})
            es_analysis = brain_analysis.get("ES", {})
            ctx["hmm_state"] = es_analysis.get("trend", "Unknown")
            ctx["hmm_bias"] = es_analysis.get("bias", "Neutral")

            # Pass through enrichment for all instruments
            ctx["enrichment"] = enrichment
    except Exception:
        ctx["session"] = ""
        ctx["killzone"] = "NONE"
        ctx["in_killzone"] = False

    # ── Upcoming Events (next 7 days) ────────────────────────────
    try:
        import sqlite3
        from datetime import date, timedelta
        events_db = PROJECT_ROOT / "data" / "events.db"
        if events_db.exists():
            conn = sqlite3.connect(str(events_db))
            conn.row_factory = sqlite3.Row
            today = date.today().isoformat()
            week_out = (date.today() + timedelta(days=7)).isoformat()
            rows = conn.execute(
                "SELECT date, event_type, description, expected_value "
                "FROM events WHERE date >= ? AND date <= ? ORDER BY date LIMIT 10",
                (today, week_out),
            ).fetchall()
            ctx["upcoming_events"] = [dict(r) for r in rows]
            conn.close()
        else:
            ctx["upcoming_events"] = []
    except Exception:
        ctx["upcoming_events"] = []

    # ── Brain Memory (golden/death combos) ───────────────────────
    try:
        memory_path = PROJECT_ROOT / "data" / "brain_memory.json"
        if memory_path.exists():
            mem = json.loads(memory_path.read_text())
            golden = mem.get("golden_combos", {})
            death = mem.get("death_combos", {})
            # Top 3 golden combos by profit factor
            sorted_golden = sorted(golden.items(), key=lambda x: x[1].get("pf", 0), reverse=True)[:3]
            ctx["golden_combos"] = [
                {"combo": k, "pf": v.get("pf", 0), "wr": v.get("wr", 0), "trades": v.get("trades", 0)}
                for k, v in sorted_golden
            ]
            ctx["death_combos"] = [
                {"combo": k, "pf": v.get("pf", 0)}
                for k, v in list(death.items())[:3]
            ]
        else:
            ctx["golden_combos"] = []
            ctx["death_combos"] = []
    except Exception:
        ctx["golden_combos"] = []
        ctx["death_combos"] = []

    # ── Today's Stats (from sims) ────────────────────────────────
    try:
        from zoneinfo import ZoneInfo
        et = ZoneInfo("US/Eastern")
        today_str = datetime.now(et).strftime("%Y-%m-%d")
        total_pnl = 0.0
        total_trades = 0
        wins = 0
        tier_counts = {"S": 0, "A": 0, "B": 0, "C": 0}
        for path in sorted(SIMS_DIR.glob("SIM*.json")):
            try:
                sim = json.loads(path.read_text())
                for t in sim.get("trade_log", []):
                    if t.get("exit_time", "").startswith(today_str):
                        total_trades += 1
                        pnl = t.get("realized_pnl_dollars", 0)
                        total_pnl += pnl
                        if pnl > 0:
                            wins += 1
            except Exception:
                pass
        ctx["today_signals_fired"] = total_trades
        ctx["today_pnl"] = round(total_pnl, 2)
        ctx["today_wins"] = wins
        ctx["today_losses"] = total_trades - wins
        ctx["today_wr"] = round(wins / total_trades * 100, 0) if total_trades > 0 else 0
    except Exception:
        ctx["today_signals_fired"] = 0
        ctx["today_pnl"] = 0
        ctx["today_wins"] = 0
        ctx["today_losses"] = 0

    # ── Payout Progress ──────────────────────────────────────────
    try:
        payout_db = PROJECT_ROOT / "data" / "payout.db"
        if payout_db.exists():
            import sqlite3
            conn = sqlite3.connect(str(payout_db))
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT date, pnl FROM daily_pnl ORDER BY date DESC LIMIT 30"
            ).fetchall()
            profitable_days = sum(1 for r in rows if r["pnl"] > 0)
            ctx["payout_profitable_days"] = profitable_days
            ctx["payout_target_days"] = 5
            conn.close()
        else:
            ctx["payout_profitable_days"] = 0
            ctx["payout_target_days"] = 5
    except Exception:
        ctx["payout_profitable_days"] = 0
        ctx["payout_target_days"] = 5

    return JSONResponse(content=_set_cache("market_context", ctx))


# ═══════════════════════════════════════════════════════════════════════
#  Drawdown Status — real-time combined P&L and drawdown state
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/drawdown")
async def get_drawdown():
    """Real-time drawdown status — Lucid EOD trailing-drawdown model.

    The floor ratchets UP with each end-of-day high and never down; an intraday
    drop below it is a breach. Bootstraps the EOD high-water from the sims'
    realized trade history (the authoritative P&L), then checks live equity
    intraday via the tested DrawdownTracker. Returns account P&L (cumulative)
    AND the trailing-risk view (floor / high-water / cushion / status).
    """
    try:
        from collections import defaultdict
        from datetime import datetime as _dt
        from zoneinfo import ZoneInfo as _ZI
        from src.risk.drawdown import trailing_tracker_from_eod

        MAX_DD = 2000.0  # Lucid EOD trailing drawdown (LucidFlex)
        sims = _load_all_sim_jsons()
        start_total = 0.0
        cur_balance = 0.0
        unreal = 0.0
        by_day: dict[str, float] = defaultdict(float)
        for s in sims:
            bs = s.get("profile_snapshot", {}).get("balance_start",
                                                   s.get("balance_start", 50000))
            start_total += bs
            cur_balance += s.get("balance", bs)
            unreal += _compute_upnl(s.get("open_trades", []) or [])
            for t in s.get("trade_log", []):
                pnl = next((t[k] for k in ("realized_pnl_dollars", "pnl",
                            "realized_pnl", "pnl_dollars") if t.get(k) is not None), None)
                if pnl is None:
                    continue
                d = (t.get("exit_time") or t.get("exit_date") or "")[:10]
                if d:
                    by_day[d] += float(pnl)
        if start_total <= 0:
            start_total = 50000.0

        # POST-BLOW RE-BASELINE (Asif's rule, shared helper): after a blow the
        # trail restarts from baseline; pre-blow history lives in the post-mortem.
        from src.risk.drawdown import apply_blow_rebaseline
        by_day, start_total, blow_d = apply_blow_rebaseline(dict(by_day), start_total)

        # Rebuild the trailing floor from completed days (shared helper — the
        # SAME code path the live engine uses to gate breaches, so they agree).
        today_str = _dt.now(_ZI("US/Eastern")).strftime("%Y-%m-%d")
        tracker = trailing_tracker_from_eod(by_day, start_total, MAX_DD,
                                            before_date=today_str)

        # epoch realized (== cur_balance - start when never blown)
        realized = round(sum(by_day.values()), 2)
        unreal = round(unreal, 2)
        cur_equity = round(start_total + realized + unreal, 2)
        st = tracker.check_intraday(cur_equity)
        floor = round(tracker.drawdown_floor, 2)
        hwm = round(tracker.high_water_mark, 2)
        cushion = round(st.cushion, 2)
        status = st.status.value  # SAFE / CAUTION / WARNING / DANGER / BREACHED

        # Persist a durable record (risk_state.db) + surface the EOD equity curve.
        try:
            tracker.save_to_db()
        except Exception:
            logger.debug("drawdown save_to_db failed", exc_info=True)
        history = [{
            "date": r.date.isoformat(),
            "eod_equity": round(r.eod_equity, 2),
            "high_water_mark": round(r.high_water_mark, 2),
            "drawdown_floor": round(r.drawdown_floor, 2),
            "daily_pnl": round(r.daily_pnl, 2),
            "cushion": round(r.cushion, 2),
            "status": r.status.value,
        } for r in tracker.history]

        return {
            "model": "eod_trailing",
            "status": status,
            # account P&L (cumulative) — what "PnL" means on the header
            "realized_pnl": realized,
            "unrealized_pnl": unreal,
            "combined_pnl": round(realized + unreal, 2),
            "equity": cur_equity,
            # Lucid EOD trailing risk
            "high_water_mark": hwm,
            "drawdown_floor": floor,
            "max_drawdown": MAX_DD,
            "cushion": cushion,
            "cushion_pct": round(st.cushion_pct, 4),
            "days_tracked": st.days_tracked,
            # back-compat keys older widgets read (cushion = real headroom to floor)
            "remaining_to_blow": round(max(0.0, cushion), 2),
            "remaining_to_warning": round(max(0.0, cushion - 0.5 * MAX_DD), 2),
            "blow_threshold": floor,
            "warning_threshold": round(floor + 0.5 * MAX_DD, 2),
            "blow_count": 0,
            "blow_history": [],
            "per_instrument_upnl": {},
            "history": history,
            "rebaselined_after_blow": blow_d,   # None = never blown
            "message": (f"{status.title()}: ${cushion:,.0f} cushion to floor "
                        f"${floor:,.0f} (HWM ${hwm:,.0f})"
                        + (f" — trail re-baselined after the {blow_d} blow" if blow_d else "")),
        }
    except Exception as e:
        logger.exception("Error in /api/drawdown")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/postmortems")
async def list_postmortems():
    """Blow post-mortems (Asif's rule: on a $2k trailing breach the account
    re-baselines, and the epoch that blew is preserved here for review).
    Returns newest-first summaries; fetch one by name for the full record."""
    try:
        import json as _pj
        pm_dir = PROJECT_ROOT / "data" / "postmortems"
        out = []
        if pm_dir.is_dir():
            for p in sorted(pm_dir.glob("blow_*.json"), reverse=True):
                try:
                    d = _pj.loads(p.read_text())
                    out.append({
                        "name": p.name,
                        "blow_timestamp": d.get("blow_timestamp"),
                        "equity_at_breach": d.get("equity_at_breach"),
                        "high_water_mark": d.get("high_water_mark"),
                        "drawdown_floor": d.get("drawdown_floor"),
                        "epoch_realized_pnl": d.get("epoch_realized_pnl"),
                        "forced_closes": len(d.get("forced_closes") or []),
                        "blow_count": d.get("blow_count"),
                    })
                except Exception:
                    out.append({"name": p.name, "error": "unreadable"})
        return {"postmortems": out, "count": len(out),
                "note": "on a breach the trail re-baselines; each record preserves "
                        "the full epoch that blew (daily P&L curve, positions, forced closes)"}
    except Exception as e:
        logger.exception("Error in /api/postmortems")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/postmortems/{name}")
async def get_postmortem(name: str):
    """One full post-mortem record (the whole story of the epoch that blew)."""
    try:
        import json as _pj
        import re as _re
        if not _re.fullmatch(r"blow_[0-9_]+\.json", name):
            raise HTTPException(status_code=400, detail="bad name")
        p = PROJECT_ROOT / "data" / "postmortems" / name
        if not p.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return _pj.loads(p.read_text())
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/postmortems/{name}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/blows")
async def get_blow_history():
    """Account blow history — all blow events with stats."""
    try:
        from src.risk.drawdown_manager import DrawdownManager
        mgr = DrawdownManager()
        return {
            "blow_history": mgr.get_blow_history(),
            "blow_stats": mgr.get_blow_stats(),
        }
    except Exception as e:
        logger.exception("Error in /api/blows")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Daily Scorecard — aggregated today's performance across all sims
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/daily-scorecard")
async def get_daily_scorecard():
    """Today's trading performance aggregated across all sims.

    Collects trades closed today (US/Eastern), open positions, profitable
    day counts from run_history, and drawdown status.  Returns zeros
    gracefully when there are no trades.
    """
    try:
        from zoneinfo import ZoneInfo

        et = ZoneInfo("US/Eastern")
        now = datetime.now(et)
        today_str = now.strftime("%Y-%m-%d")

        # Determine current session
        try:
            from core.market_clock import classify_session
            session = classify_session()
        except Exception:
            session = "UNKNOWN"

        sims = _load_all_sim_jsons()

        # ── Collect today's closed trades ────────────────────────────
        todays_trades: list[dict[str, Any]] = []
        total_open_positions = 0
        total_daily_loss = 0.0
        profitable_days_cycle = 0

        # Account equity = starting capital + net P&L across all sims
        # (NOT the sum of all sim balances, which would be N × $50K)
        account_start = 50000.0  # single prop firm account
        total_net_pnl = 0.0

        for sim_data in sims:
            # Open positions
            total_open_positions += len(sim_data.get("open_trades", []))

            # Net P&L from this sim
            profile = sim_data.get("profile_snapshot", {})
            sim_start = profile.get("balance_start", 50000)
            total_net_pnl += sim_data.get("balance", sim_start) - sim_start

            # Daily loss across sims
            total_daily_loss += abs(sim_data.get("daily_loss", 0))

            # Scan trade_log for trades closed today
            for trade in sim_data.get("trade_log", []):
                exit_time_str = trade.get("exit_time")
                if not exit_time_str:
                    continue
                try:
                    exit_dt = datetime.fromisoformat(exit_time_str)
                    if exit_dt.astimezone(et).strftime("%Y-%m-%d") == today_str:
                        todays_trades.append(trade)
                except (ValueError, TypeError):
                    continue

            # Profitable days counted AFTER aggregation (combined brain P&L per day)

        # ── Calculate unrealized P&L from open positions ─────────────
        open_upnl = 0.0
        open_count = 0
        for sim_data in sims:
            for trade in sim_data.get("open_trades", []):
                open_count += 1
                entry = trade.get("entry_price", 0)
                direction = trade.get("direction", "")
                qty = trade.get("qty", 1)
                pv = trade.get("point_value", 5.0)
                inst = trade.get("instrument", "")
                try:
                    from core.data_service import get_latest_price
                    current = get_latest_price(inst)
                    if current and entry > 0:
                        if direction == "LONG":
                            open_upnl += (current - entry) * qty * pv
                        else:
                            open_upnl += (entry - current) * qty * pv
                except Exception:
                    pass

        # ── Aggregate stats ──────────────────────────────────────────
        wins = [t for t in todays_trades if (t.get("realized_pnl_dollars") or 0) > 0]
        losses = [t for t in todays_trades if (t.get("realized_pnl_dollars") or 0) <= 0]
        net_pnl = round(sum(t.get("realized_pnl_dollars", 0) for t in todays_trades), 2)

        # Best and worst trade
        best_trade: dict[str, Any] | None = None
        worst_trade: dict[str, Any] | None = None

        if todays_trades:
            best = max(todays_trades, key=lambda t: t.get("realized_pnl_dollars", 0))
            worst = min(todays_trades, key=lambda t: t.get("realized_pnl_dollars", 0))
            best_trade = {
                "instrument": best.get("instrument", ""),
                "direction": best.get("direction", ""),
                "pnl": round(best.get("realized_pnl_dollars", 0), 2),
                "setup": best.get("signal_mode", ""),
            }
            worst_trade = {
                "instrument": worst.get("instrument", ""),
                "direction": worst.get("direction", ""),
                "pnl": round(worst.get("realized_pnl_dollars", 0), 2),
                "setup": worst.get("signal_mode", ""),
            }

        # Count profitable days from COMBINED brain P&L per day (not per-sim)
        from collections import defaultdict
        daily_combined: dict[str, float] = defaultdict(float)
        for sim_data in sims:
            for trade in sim_data.get("trade_log", []):
                exit_t = trade.get("exit_time", "")
                if not exit_t:
                    continue
                try:
                    day = datetime.fromisoformat(exit_t).astimezone(et).strftime("%Y-%m-%d")
                    daily_combined[day] += trade.get("realized_pnl_dollars", 0)
                except (ValueError, TypeError):
                    continue
        # Count days with positive combined P&L (including today)
        if net_pnl > 0:
            daily_combined[today_str] = net_pnl  # Ensure today is counted
        profitable_days_cycle = sum(1 for pnl in daily_combined.values() if pnl > 0)

        # Load Lucid rules for drawdown + payout config
        max_drawdown = 2500.0
        payout_target_days = 5
        try:
            import yaml
            lucid_path = PROJECT_ROOT / "config" / "lucid_rules.yaml"
            if lucid_path.exists():
                rules = yaml.safe_load(lucid_path.read_text()) or {}
                max_drawdown = float(rules.get("drawdown", {}).get("max_drawdown", 2500))
                payout_target_days = int(rules.get("payout", {}).get("min_profitable_days", 5))
        except Exception:
            pass

        # daily_drawdown_used is the sum of losses today (absolute value
        # of negative daily_loss fields tracked per sim).  drawdown_remaining
        # is how much room is left before hitting the limit.
        drawdown_remaining = round(max(max_drawdown - total_daily_loss, 0), 2)

        scorecard = {
            "date": today_str,
            "session": session,
            "trades_today": len(todays_trades) + open_count,
            "wins": len(wins),
            "losses": len(losses),
            "net_pnl": net_pnl,
            "open_count": open_count,
            "open_upnl": round(open_upnl, 2),
            "best_trade": best_trade,
            "worst_trade": worst_trade,
            "open_positions": total_open_positions,
            "profitable_days_cycle": profitable_days_cycle,
            "payout_target_days": payout_target_days,
            "account_equity": round(account_start + total_net_pnl, 2),
            "daily_drawdown_used": round(total_daily_loss, 2),
            "drawdown_remaining": drawdown_remaining,
        }

        return JSONResponse(content=scorecard)

    except Exception as e:
        logger.exception("Error in /api/daily-scorecard")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Payout Tracker — real cycle tracking per Lucid rules
# ═══════════════════════════════════════════════════════════════════════

def _build_payout_tracker():
    """Build a PayoutTracker from sim trade history.

    Always reconstructs from sim JSON trade logs (source of truth) rather
    than relying on a cached DB — new trades come in throughout the day.
    """
    from src.risk.payout import PayoutTracker
    from zoneinfo import ZoneInfo
    from collections import defaultdict

    et = ZoneInfo("US/Eastern")

    # Load Lucid rules
    min_profitable_days = 5
    first_10k_split = 1.0
    standard_split = 0.90
    try:
        import yaml
        lucid_path = PROJECT_ROOT / "config" / "lucid_rules.yaml"
        if lucid_path.exists():
            rules = yaml.safe_load(lucid_path.read_text()) or {}
            payout_cfg = rules.get("payout", {})
            min_profitable_days = int(payout_cfg.get("min_profitable_days", 5))
            first_10k_split = float(payout_cfg.get("first_10k_split", 1.0))
            standard_split = float(payout_cfg.get("standard_split", 0.90))
    except Exception:
        pass

    tracker = PayoutTracker(
        min_profitable_days=min_profitable_days,
        first_10k_split=first_10k_split,
        standard_split=standard_split,
    )

    # Reconstruct from sim trade logs — always fresh
    sims = _load_all_sim_jsons()
    daily_pnl: dict[date, dict] = defaultdict(lambda: {"pnl": 0.0, "trades": 0})

    for sim_data in sims:
        for trade in sim_data.get("trade_log", []):
            exit_time_str = trade.get("exit_time")
            pnl = trade.get("realized_pnl_dollars")
            if not exit_time_str or pnl is None:
                continue
            try:
                exit_dt = datetime.fromisoformat(exit_time_str)
                trade_date = exit_dt.astimezone(et).date()
                daily_pnl[trade_date]["pnl"] += pnl
                daily_pnl[trade_date]["trades"] += 1
            except (ValueError, TypeError):
                continue

    # Feed sorted daily records into tracker
    for d in sorted(daily_pnl.keys()):
        record = daily_pnl[d]
        tracker.record_day(d, record["pnl"], record["trades"])

    return tracker


def _compute_today_unrealized(sims: list[dict]) -> float:
    """Sum unrealized P&L across all open positions using live prices."""
    total = 0.0
    for sim_data in sims:
        for trade in sim_data.get("open_trades", []):
            entry = trade.get("entry_price", 0)
            direction = trade.get("direction", "")
            qty = trade.get("qty", 1)
            pv = trade.get("point_value", 5.0)
            inst = trade.get("instrument", "")
            price = _get_latest_price(inst)
            if price is not None and entry > 0:
                if direction == "LONG":
                    total += (price - entry) * qty * pv
                else:
                    total += (entry - price) * qty * pv
    return round(total, 2)


@app.get("/api/payout")
async def get_payout_status():
    """Full payout cycle status — profitable days, eligibility, split, net P&L.

    Cycle P&L includes both realized (closed trades) and unrealized (open
    positions) so the dashboard always shows current total.
    """
    try:
        tracker = _build_payout_tracker()
        state = tracker.get_state()
        all_time = tracker.all_time_stats()

        # Add unrealized P&L from open positions to cycle total
        sims = _load_all_sim_jsons()
        unrealized = _compute_today_unrealized(sims)
        live_cycle_pnl = round(state.total_pnl + unrealized, 2)

        return JSONResponse(content={
            "cycle_number": state.cycle_number,
            "profitable_days": state.profitable_days,
            "profitable_days_needed": state.profitable_days_needed,
            "days_until_eligible": state.days_until_eligible,
            "eligible": state.eligible,
            "cycle_pnl": live_cycle_pnl,
            "cycle_pnl_realized": round(state.total_pnl, 2),
            "cycle_pnl_unrealized": unrealized,
            "current_split": state.current_split,
            "split_label": f"{int(state.current_split * 100)}%",
            "total_payout": round(state.total_payout, 2),
            "all_time": {
                "total_days": all_time["total_days"],
                "profitable_days": all_time["profitable_days"],
                "red_days": all_time["red_days"],
                "day_win_rate": round(all_time["day_win_rate"] * 100, 1),
                "total_pnl": round(all_time["total_pnl"] + unrealized, 2),
                "avg_daily_pnl": round(all_time["avg_daily_pnl"], 2),
            },
            "daily_records": [
                {
                    "date": r.date.isoformat(),
                    "pnl": round(r.pnl, 2),
                    "trade_count": r.trade_count,
                    "is_profitable": r.is_profitable,
                }
                for r in state.daily_records[-10:]  # last 10 days
            ],
        })
    except Exception as e:
        logger.exception("Error in /api/payout")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/payout/record-day")
async def record_payout_day(request: Request):
    """Manually record a trading day's P&L for payout tracking.

    Body: {"date": "2026-03-17", "pnl": 250.0, "trade_count": 3}
    """
    try:
        body = await request.json()
        trading_date = date.fromisoformat(body["date"])
        pnl = float(body["pnl"])
        trade_count = int(body.get("trade_count", 0))

        tracker = _build_payout_tracker()
        state = tracker.record_day(trading_date, pnl, trade_count)

        return JSONResponse(content={
            "status": "ok",
            "profitable_days": state.profitable_days,
            "days_until_eligible": state.days_until_eligible,
            "eligible": state.eligible,
            "cycle_pnl": round(state.total_pnl, 2),
        })
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing field: {e}")
    except Exception as e:
        logger.exception("Error in /api/payout/record-day")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Demo / Replay Mode
# ═══════════════════════════════════════════════════════════════════════

REPLAYS_DIR = PROJECT_ROOT / "data" / "replays"


@app.get("/api/replay/list")
async def list_replays():
    """List available replay days."""
    replays = []
    if REPLAYS_DIR.exists():
        for p in sorted(REPLAYS_DIR.glob("*_day.json")):
            try:
                d = json.loads(p.read_text())
                replays.append({
                    "file": p.stem,
                    "label": d.get("label", p.stem),
                    "date": d.get("date", ""),
                    "net_pnl": d.get("net_pnl", 0),
                    "total_trades": d.get("total_trades", 0),
                    "wins": d.get("wins", 0),
                })
            except Exception:
                pass
    return JSONResponse(content=replays)


@app.get("/api/replay/{name}")
async def get_replay(name: str):
    """Get full replay data for a specific day."""
    path = REPLAYS_DIR / f"{name}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Replay '{name}' not found")
    try:
        data = json.loads(path.read_text())
        return JSONResponse(content=data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Backtest Results — "Why Trust This?"
# ═══════════════════════════════════════════════════════════════════════

BACKTEST_REPORT_PATH = PROJECT_ROOT / "reports" / "backtest_results.md"


@app.get("/api/backtest-results")
async def get_backtest_results():
    """Parsed backtest results for the dashboard.

    Only a CLEAN out-of-sample report is trustworthy here. The legacy
    reports/backtest_results.md is the pre-leakage-fix 2026-03-17 run
    (in-sample; leakage signature: PF 2.54, MOMENTUM_BURST 11.04) — serving it
    as headline "proof" misled the Performance/Proof tabs, so we withhold it.
    The validated edge (ORB/NQ, 6/6 OOS walk-forward) lives on the Paper Edge
    tab. Drop a clean OOS report at reports/backtest_results_clean.md to
    re-enable this endpoint.
    """
    try:
        clean_path = PROJECT_ROOT / "reports" / "backtest_results_clean.md"
        if not clean_path.exists():
            return JSONResponse(content={
                "available": False,
                "reason": ("No clean out-of-sample backtest report yet. The legacy report "
                           "is pre-leakage-fix (in-sample) and is not shown as proof — see "
                           "the Paper Edge tab for the validated ORB/NQ OOS edge."),
            })

        text = clean_path.read_text()
        # Parse key metrics from the markdown
        import re

        def _extract(pattern: str, default: str = "0") -> str:
            m = re.search(pattern, text)
            return m.group(1) if m else default

        total = int(_extract(r"Total trades: (\d+)"))
        winners = int(_extract(r"Winners: (\d+)"))
        losers = int(_extract(r"Losers: (\d+)"))
        net_pnl = float(_extract(r"Net P&L: \$([\d.-]+)"))
        avg_win = float(_extract(r"Average win: \$([\d.-]+)"))
        avg_loss = float(_extract(r"Average loss: \$([\d.-]+)"))
        pf = float(_extract(r"Profit factor: ([\d.]+)"))
        max_dd = float(_extract(r"Max drawdown: \$([\d.]+)"))
        max_consec = int(_extract(r"Max consecutive losses: (\d+)"))
        win_rate = round(winners / total * 100, 1) if total > 0 else 0

        # Parse per-strategy results
        strategies = []
        for m in re.finditer(
            r"### (\w+)\n- Signals: (\d+) \| Wins: (\d+) \| \*\*Win rate: ([\d.]+)%\*\*\n"
            r"- Avg win: \$([\d.-]+) \| Avg loss: \$([\d.-]+) \| Profit factor: ([\d.]+)",
            text,
        ):
            strategies.append({
                "name": m.group(1),
                "trades": int(m.group(2)),
                "wins": int(m.group(3)),
                "win_rate": float(m.group(4)),
                "avg_win": float(m.group(5)),
                "avg_loss": float(m.group(6)),
                "profit_factor": float(m.group(7)),
            })

        # Parse time-of-day results
        time_windows = []
        for m in re.finditer(
            r"\*\*([\d:]+[-][\d:]+)\*\*: (\d+) trades, \*\*([\d.]+)% win rate\*\*",
            text,
        ):
            time_windows.append({
                "window": m.group(1),
                "trades": int(m.group(2)),
                "win_rate": float(m.group(3)),
            })

        # Parse tier results
        tiers = []
        for m in re.finditer(
            r"\*\*(\w+)\*\*: (\d+) trades, (\d+) wins, \*\*([\d.]+)% win rate\*\*, avg win \$([\d.-]+)",
            text,
        ):
            tiers.append({
                "tier": m.group(1),
                "trades": int(m.group(2)),
                "wins": int(m.group(3)),
                "win_rate": float(m.group(4)),
                "avg_win": float(m.group(5)),
            })

        return JSONResponse(content={
            "available": True,
            "sample_type": "out_of_sample",
            "total_trades": total,
            "winners": winners,
            "losers": losers,
            "win_rate": win_rate,
            "net_pnl": net_pnl,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": pf,
            "max_drawdown": max_dd,
            "max_consecutive_losses": max_consec,
            "strategies": strategies,
            "time_windows": time_windows,
            "tiers": tiers,
            "plain_english": (
                f"Across {total} out-of-sample trades, net P&L was ${net_pnl:,.0f}. "
                f"Winners averaged ${avg_win:.0f}, losers averaged ${abs(avg_loss):.0f}. "
                f"For every $1 lost, ${pf:.1f} was made back (profit factor). "
                f"The worst streak was {max_consec} losses in a row; max drawdown ${max_dd:.0f}. "
                f"Paper/analysis only."
            ),
        })
    except Exception as e:
        logger.exception("Error in /api/backtest-results")
        return JSONResponse(content={"available": False, "error": str(e)})


@app.get("/api/monte-carlo")
async def get_monte_carlo():
    """Monte Carlo simulation results."""
    try:
        mc_path = PROJECT_ROOT / "reports" / "monte_carlo_results.md"
        if not mc_path.exists():
            return JSONResponse(content={"available": False})

        text = mc_path.read_text()
        import re

        configs = []
        # Split into sections by "## Label (N trades, N days)"
        sections = re.split(r'\n---\n', text)
        for section in sections:
            header = re.search(r'## (.+?) \((\d+) trades, (\d+) days\)', section)
            if not header:
                continue
            label = header.group(1)
            trades = int(header.group(2))
            days = int(header.group(3))

            def _extract(pattern, default="0"):
                m = re.search(pattern, section)
                return m.group(1).replace(",", "").replace("-", "") if m else default

            configs.append({
                "label": label,
                "trades": trades,
                "days": days,
                "pnl_p5": int(_extract(r"5th percentile.*?\$([\d,\-]+)")),
                "pnl_p50": int(_extract(r"50th percentile.*?\$([\d,\-]+)")),
                "pnl_p95": int(_extract(r"95th percentile.*?\$([\d,\-]+)")),
                "prob_profit": float(_extract(r"Probability of profit > \$0:\s+\*\*([\d.]+)%")),
                "daily_median": int(_extract(r"Median daily P&L:\s+\$([\d,\-]+)")),
                "worst_day": int(_extract(r"Worst day.*?\$([\d,\-]+)")),
                "best_day": int(_extract(r"Best day.*?\$([\d,\-]+)")),
                "dd_median": int(_extract(r"Median max drawdown:\s+\$([\d,\-]+)")),
                "dd_worst": int(_extract(r"Worst max drawdown.*?\$([\d,\-]+)")),
                "prob_ruin": float(_extract(r"Prob of breaching.*?([\d.]+)%")),
                "green_days": int(_extract(r"Median green days.*?(\d+) \(")),
                "green_pct": int(_extract(r"Median green days.*?\d+ \((\d+)%\)")),
                "streak_median": int(_extract(r"Median worst streak:\s+(\d+)")),
                "streak_p90": int(_extract(r"90th percentile:\s+(\d+)")),
            })

        return JSONResponse(content={"available": True, "configs": configs})
    except Exception as e:
        logger.exception("Error in /api/monte-carlo")
        return JSONResponse(content={"available": False, "error": str(e)})


# ═══════════════════════════════════════════════════════════════════════
#  Daily Summary Card — shareable daily snapshot
# ═══════════════════════════════════════════════════════════════════════

DAILY_REPORTS_DIR = PROJECT_ROOT / "reports" / "daily"

# The only out-of-sample-validated futures edge. Sourced from the frozen rolling
# walk-forward (NQ ORB, 6/6 positive OOS windows, clean data 2022–2026 —
# reports/wf_survivors_2026-06-16.md). Replaces a previously hardcoded
# "PF 3.16 / 39.7% WR / $293/day" block that matched neither the DB nor any
# report (it was fabricated). Paper / analysis only — not live, not funded.
_VALIDATED_EDGE = {
    "strategy": "ORB / NQ",
    "evidence": "6/6 OOS walk-forward windows",
    "profit_factor": 1.86,
    "oos_net": 39973,
    "approx_per_year_per_contract": 10000,
    "note": "validated out-of-sample (paper)",
}


@app.get("/api/daily-card")
async def get_daily_card():
    """Pre-formatted daily summary card for sharing and archival.

    Aggregates today's trades from all SIM*.json files and returns
    structured data plus a ready-to-share text summary.  Automatically
    saves the summary to reports/daily/YYYY-MM-DD.md.
    """
    try:
        from zoneinfo import ZoneInfo

        et = ZoneInfo("US/Eastern")
        now = datetime.now(et)
        today_str = now.strftime("%Y-%m-%d")
        display_date = now.strftime("%B %d, %Y")  # e.g. "March 17, 2026"

        sims = _load_all_sim_jsons()

        # ── Collect today's closed trades ────────────────────────────
        todays_trades: list[dict[str, Any]] = []
        profitable_days_cycle = 0

        # Collect ALL trades for combined daily P&L calculation
        from collections import defaultdict as _dd
        all_daily_pnl: dict[str, float] = _dd(float)

        for sim_data in sims:
            for trade in sim_data.get("trade_log", []):
                exit_time_str = trade.get("exit_time")
                if not exit_time_str:
                    continue
                try:
                    exit_dt = datetime.fromisoformat(exit_time_str)
                    trade_day = exit_dt.astimezone(et).strftime("%Y-%m-%d")
                    pnl = trade.get("realized_pnl_dollars", 0)
                    all_daily_pnl[trade_day] += pnl
                    if trade_day == today_str:
                        todays_trades.append(trade)
                except (ValueError, TypeError):
                    continue

        # Count profitable days from COMBINED brain P&L per day
        profitable_days_cycle = sum(1 for pnl in all_daily_pnl.values() if pnl > 0)

        # ── Aggregate stats ──────────────────────────────────────────
        wins = [t for t in todays_trades if (t.get("realized_pnl_dollars") or 0) > 0]
        losses = [t for t in todays_trades if (t.get("realized_pnl_dollars") or 0) <= 0]
        net_pnl = round(sum(t.get("realized_pnl_dollars", 0) for t in todays_trades), 2)
        is_green = net_pnl > 0  # a "green"/profitable day = net P&L positive today

        win_rate = round(len(wins) / len(todays_trades) * 100, 1) if todays_trades else 0.0

        # Best trade
        best_trade: dict[str, Any] | None = None
        if todays_trades:
            best = max(todays_trades, key=lambda t: t.get("realized_pnl_dollars", 0))
            best_instrument = best.get("instrument", "")
            best_setup = best.get("signal_mode", best.get("notes", ""))
            best_pnl = round(best.get("realized_pnl_dollars", 0), 2)
            best_trade = {
                "instrument": best_instrument,
                "setup": best_setup,
                "pnl": best_pnl,
                "direction": best.get("direction", ""),
            }

        # ── Build text summary ───────────────────────────────────────
        pnl_sign = "+" if net_pnl >= 0 else "-"
        pnl_display = f"{pnl_sign}${abs(net_pnl):,.0f}"

        best_line = "Best: --"
        bp_sign = "+"
        if best_trade:
            bp_sign = "+" if best_trade["pnl"] >= 0 else "-"
            best_line = f"Best: {best_trade['instrument']} {best_trade['setup']} {bp_sign}${abs(best_trade['pnl']):,.0f}"

        green_check = "\u2705" if is_green else "\u274c"
        text_summary = (
            f"Asif's Futures Signals \u2014 {display_date}\n"
            f"Signals: {len(todays_trades)} | Wins: {len(wins)} | Losses: {len(losses)}\n"
            f"Net P&L: {pnl_display}\n"
            f"{best_line}\n"
            f"Profitable Day: {green_check} ({profitable_days_cycle}/5 toward payout)\n"
            f"Validated edge: {_VALIDATED_EDGE['strategy']} — {_VALIDATED_EDGE['evidence']}, "
            f"PF {_VALIDATED_EDGE['profit_factor']} (~${_VALIDATED_EDGE['approx_per_year_per_contract']:,}/yr/contract, paper)"
        )

        # ── Save to reports/daily/ ───────────────────────────────────
        DAILY_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = DAILY_REPORTS_DIR / f"{today_str}.md"

        md_content = (
            f"# Daily Summary \u2014 {display_date}\n\n"
            f"```\n{text_summary}\n```\n\n"
            f"## Details\n\n"
            f"| Metric | Value |\n"
            f"|--------|-------|\n"
            f"| Date | {today_str} |\n"
            f"| Trades | {len(todays_trades)} |\n"
            f"| Wins | {len(wins)} |\n"
            f"| Losses | {len(losses)} |\n"
            f"| Net P&L | {pnl_display} |\n"
            f"| Win Rate | {win_rate}% |\n"
            f"| Profitable Day | {'Yes' if is_green else 'No'} |\n"
            f"| Profitable Days (cycle) | {profitable_days_cycle}/5 |\n"
        )

        if best_trade:
            md_content += (
                f"\n## Best Trade\n\n"
                f"- **Instrument:** {best_trade['instrument']}\n"
                f"- **Setup:** {best_trade['setup']}\n"
                f"- **Direction:** {best_trade['direction']}\n"
                f"- **P&L:** {bp_sign}${abs(best_trade['pnl']):,.2f}\n"
            )

        md_content += (
            f"\n## Validated Edge (out-of-sample)\n\n"
            f"- Strategy: {_VALIDATED_EDGE['strategy']}\n"
            f"- Evidence: {_VALIDATED_EDGE['evidence']}\n"
            f"- Profit Factor (OOS): {_VALIDATED_EDGE['profit_factor']}\n"
            f"- OOS net: ${_VALIDATED_EDGE['oos_net']:,} (~${_VALIDATED_EDGE['approx_per_year_per_contract']:,}/yr/contract)\n"
            f"- {_VALIDATED_EDGE['note']}\n"
        )

        report_path.write_text(md_content)
        logger.info("Daily card saved to %s", report_path)

        # ── Build response ───────────────────────────────────────────
        card = {
            "date": today_str,
            "trades": len(todays_trades),
            "wins": len(wins),
            "losses": len(losses),
            "net_pnl": net_pnl,
            "best_trade": best_trade,
            "win_rate": win_rate,
            "is_green": is_green,
            "profitable_days": profitable_days_cycle,
            "validated_edge": _VALIDATED_EDGE,
            "text_summary": text_summary,
        }

        return JSONResponse(content=card)

    except Exception as e:
        logger.exception("Error in /api/daily-card")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Sim Endpoints
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/sims")
async def get_all_sims():
    """Return summary data for active sims only (disabled sims excluded)."""
    try:
        sims = _load_all_sim_jsons()
        # Filter to only enabled sims using sim_config.yaml
        sim_cfg = _load_sim_config()
        enabled_ids = set()
        for sid, profile in sim_cfg.get("sims", {}).items():
            if profile.get("enabled", True):
                enabled_ids.add(sid)
        active_sims = [s for s in sims if s.get("sim_id", "") in enabled_ids]
        summaries = [_sim_summary(s) for s in active_sims]
        return JSONResponse(content=summaries)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/sims")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sim/{sim_id}")
async def get_sim(sim_id: str):
    """Return full state for a single sim including trade_log with computed stats."""
    try:
        sim_id = sim_id.upper()
        data = _load_sim_json(sim_id)
        # Enrich with computed stats (pnl, win_rate, drawdown, etc.)
        summary = _sim_summary(data)
        # Merge summary into raw data so the modal gets both
        data.update({
            "pnl": summary.get("pnl", 0),
            "pnl_pct": summary.get("pnl_pct", 0),
            "win_rate": summary.get("win_rate", 0),
            "total_trades": summary.get("total_trades", 0),
            "drawdown": summary.get("drawdown", 0),
            "drawdown_pct": summary.get("drawdown_pct", 0),
            "equity": summary.get("equity", data.get("balance", 50000)),
            "upnl": summary.get("upnl", 0),
            "name": summary.get("name", sim_id),
            "instrument": summary.get("instrument", ""),
            "signal_mode": summary.get("signal_mode", ""),
        })
        return JSONResponse(content=data)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/sim/%s", sim_id)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sim/{sim_id}/reset")
async def reset_sim(sim_id: str):
    """Reset a dead sim back to starting balance."""
    try:
        sim_id = sim_id.upper()
        data = _load_sim_json(sim_id)

        if not data.get("is_dead", False):
            raise HTTPException(status_code=400, detail=f"{sim_id} is not dead — nothing to reset")

        # Load sim config to get profile and global defaults
        config = _load_sim_config()
        global_cfg = config.get("_global", {})
        sim_profile = config.get("sims", {}).get(sim_id, {})

        if not sim_profile:
            raise HTTPException(status_code=404, detail=f"No sim config found for {sim_id}")

        from simulation.sim_portfolio import SimPortfolio
        portfolio = SimPortfolio(sim_id, sim_profile, global_cfg)
        portfolio.load()
        portfolio.reset()

        return JSONResponse(content={
            "status": "ok",
            "sim_id": sim_id,
            "message": f"{sim_id} reset to starting balance",
            "new_balance": portfolio.balance,
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error resetting %s", sim_id)
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Trade Endpoints
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/trades/recent")
async def get_recent_trades(limit: int = Query(50, ge=1, le=5000)):
    """Last N closed trades across all sims, sorted by exit_time desc.

    Cap raised 500->5000: the Lounge floor overlay + SimDetail both request
    limit=2000 to pull the full eval-account trade history. At 500 the request
    422'd, so every strategy card fell back to 'untested' despite real trades.
    """
    try:
        sims = _load_all_sim_jsons()
        all_trades = []
        for sim_data in sims:
            for trade in sim_data.get("trade_log", []):
                if trade.get("exit_time"):
                    all_trades.append(trade)

        # Sort by exit_time descending
        all_trades.sort(key=lambda t: t.get("exit_time", ""), reverse=True)
        return JSONResponse(content=all_trades[:limit])
    except Exception as e:
        logger.exception("Error in /api/trades/recent")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/trades/open")
async def get_open_trades():
    """All currently open trades across all sims, enriched with live prices."""
    try:
        sims = _load_all_sim_jsons()
        open_trades = []
        for sim_data in sims:
            sim_id = sim_data.get("sim_id", "")
            for trade in sim_data.get("open_trades", []):
                enriched = _enrich_open_trade(trade)
                enriched["sim_id"] = sim_id
                open_trades.append(enriched)
        return JSONResponse(content=open_trades)
    except Exception as e:
        logger.exception("Error in /api/trades/open")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/trades/{sim_id}/history")
async def get_trade_history(
    sim_id: str,
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """Paginated trade log for one sim."""
    try:
        sim_id = sim_id.upper()
        data = _load_sim_json(sim_id)
        trade_log = data.get("trade_log", [])

        # Most recent first
        trade_log_sorted = list(reversed(trade_log))
        page = trade_log_sorted[offset : offset + limit]

        return JSONResponse(content={
            "sim_id": sim_id,
            "total": len(trade_log),
            "offset": offset,
            "limit": limit,
            "trades": page,
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/trades/%s/history", sim_id)
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Market Data
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/chart")
async def get_chart_data(
    symbol: str = Query("ES", description="Instrument symbol"),
    interval: str = Query("5m", description="Bar interval"),
    period: str = Query("5d", description="Lookback period"),
):
    """OHLCV candle data from yfinance."""
    try:
        from core.data_service import fetch_live_bars
        df = fetch_live_bars(symbol, interval=interval, period=period)

        if df.empty:
            return JSONResponse(content=[])

        candles = []
        for ts, row in df.iterrows():
            candles.append({
                "time": ts.isoformat(),
                "open": round(float(row.get("open", 0)), 2),
                "high": round(float(row.get("high", 0)), 2),
                "low": round(float(row.get("low", 0)), 2),
                "close": round(float(row.get("close", 0)), 2),
                "volume": int(row.get("volume", 0)),
            })

        return JSONResponse(content=candles)
    except Exception as e:
        logger.exception("Error in /api/chart")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/last-price")
async def get_last_price(symbol: str = Query("ES", description="Instrument symbol")):
    """Latest close price for an instrument."""
    try:
        from core.data_service import get_latest_price
        price = get_latest_price(symbol)
        if price is None:
            raise HTTPException(status_code=404, detail=f"No price data for {symbol}")
        return JSONResponse(content={"symbol": symbol, "price": round(price, 2)})
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/last-price")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/live")
async def get_live_feed(symbol: str = Query("ES", description="Instrument symbol")):
    """Broker-grade live 1m feed (Tradovate relay :7995) with yfinance fallback."""
    from dashboard.live_feed import get_live
    return JSONResponse(content=get_live(symbol))


@app.get("/api/status")
async def get_status():
    """System status: runtime state, market hours, heartbeat, started_at."""
    try:
        # Runtime state — read from heartbeat file written by the daemon
        # process (the dashboard subprocess has its own RUNTIME singleton
        # that is never transitioned, so we must read the daemon's state).
        heartbeat = _load_heartbeat()
        try:
            runtime_info = {
                "state": heartbeat.get("state", "UNKNOWN") if heartbeat else "OFFLINE",
                "kill_switch": heartbeat.get("kill_switch", False) if heartbeat else False,
                "kill_reason": None,
                "can_enter": heartbeat.get("state") == "TRADING_ENABLED" if heartbeat else False,
                "can_exit": heartbeat.get("state") in ("TRADING_ENABLED", "DEGRADED", "EXIT_ONLY") if heartbeat else False,
                "started_at": None,
            }
        except Exception:
            runtime_info = {"state": "UNKNOWN", "error": "Could not load runtime state"}

        # Market hours
        try:
            from core.market_clock import is_rth, is_eth, classify_session, now_et
            now = now_et()
            market_info = {
                "is_rth": is_rth(),
                "is_eth": is_eth(),
                "session": classify_session(),
                "time_et": now.isoformat(),
            }
        except Exception:
            market_info = {"error": "Could not load market clock"}

        # Heartbeat freshness — so a dead daemon reads as STALE, not a green
        # state string forever. Age in seconds + alive flag (fresh < 180s).
        heartbeat_age_seconds = None
        engine_alive = False
        try:
            _ts = (heartbeat or {}).get("timestamp")
            if _ts:
                _hb_dt = datetime.fromisoformat(_ts)
                if _hb_dt.tzinfo is None:
                    _hb_dt = _hb_dt.replace(tzinfo=timezone.utc)
                heartbeat_age_seconds = int(
                    (datetime.now(timezone.utc) - _hb_dt.astimezone(timezone.utc)).total_seconds())
                engine_alive = heartbeat_age_seconds < 180
        except Exception:
            heartbeat_age_seconds = None
            engine_alive = False

        return JSONResponse(content={
            "runtime": runtime_info,
            "market": market_info,
            "heartbeat": heartbeat,
            "heartbeat_age_seconds": heartbeat_age_seconds,
            "engine_alive": engine_alive,
            "dashboard_started_at": _STARTED_AT,
        })
    except Exception as e:
        logger.exception("Error in /api/status")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  Analytics
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/signals/recent")
async def get_recent_signals(limit: int = Query(50, ge=1, le=500)):
    """Recent signals from analytics.db signal_log, filtered for price validity."""
    try:
        db = _get_analytics_db()
        signals = db.get_recent_signals(limit=limit * 2)  # fetch extra, filter below

        # Filter out stale signals with strict validation
        filtered = []
        for s in signals:
            inst = s.get("instrument", "")
            entry = s.get("entry_price", 0)
            if inst and entry > 0:
                try:
                    from core.data_service import get_latest_price
                    live = get_latest_price(inst)
                    if live:
                        direction = s.get("direction", "")
                        stop = s.get("stop_price", 0)
                        target = s.get("target_price", 0)
                        # Full validation
                        if direction == "LONG":
                            if live <= stop or live >= target:
                                continue
                        elif direction == "SHORT":
                            if live >= stop or live <= target:
                                continue
                        # Entry divergence
                        max_div = 0.005 if inst in ("ES", "NQ") else 0.003
                        if abs(live - entry) / live > max_div:
                            continue
                except Exception:
                    pass
            filtered.append(s)
            if len(filtered) >= limit:
                break

        return JSONResponse(content=filtered)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/signals/recent")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/signals/latest")
async def get_latest_signals():
    """Latest TheBrain decisions, filtered for live price validity."""
    try:
        if INSTRUMENT_STATES_PATH.exists():
            data = json.loads(INSTRUMENT_STATES_PATH.read_text())
            if isinstance(data, list):
                data = {"instruments": data, "brain": {}, "brain_decisions": []}
            decisions = data.get("brain_decisions", [])

            # Get live prices for validation
            from core.data_service import get_latest_price
            live_prices = {}
            for inst in ["ES", "NQ", "GC"]:
                p = get_latest_price(inst)
                if p:
                    live_prices[inst] = p

            # Split into valid and expired
            valid = []
            expired = []
            for d in decisions:
                is_valid, reason = _is_signal_valid(d, live_prices)
                if is_valid:
                    valid.append(d)
                else:
                    d_copy = dict(d)
                    d_copy["expired_reason"] = reason
                    expired.append(d_copy)

            return JSONResponse(content={
                "decisions": valid,
                "expired": expired[:5],  # only show top 5 expired
                "count": len(valid),
                "total_scanned": len(decisions),
                "live_prices": live_prices,
            })
        return JSONResponse(content={"decisions": [], "expired": [], "count": 0})
    except Exception as e:
        logger.exception("Error in /api/signals/latest")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/equity-curve")
async def get_equity_curve():
    """Aggregate equity curve across all sims.

    Combines all trade_logs chronologically and computes a running total P&L.
    """
    try:
        sims = _load_all_sim_jsons()
        all_trades = []
        for sim_data in sims:
            for trade in sim_data.get("trade_log", []):
                if trade.get("exit_time") and trade.get("realized_pnl_dollars") is not None:
                    all_trades.append({
                        "time": trade["exit_time"],
                        "pnl": trade["realized_pnl_dollars"],
                        "sim_id": trade.get("sim_id", sim_data.get("sim_id", "")),
                    })

        # Sort chronologically
        all_trades.sort(key=lambda t: t["time"])

        # Build running total
        cumulative = 0.0
        curve = []
        for trade in all_trades:
            cumulative = round(cumulative + trade["pnl"], 2)
            curve.append({
                "time": trade["time"],
                "pnl": trade["pnl"],
                "cumulative_pnl": cumulative,
                "sim_id": trade["sim_id"],
            })

        return JSONResponse(content=curve)
    except Exception as e:
        logger.exception("Error in /api/equity-curve")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  AI Endpoints — OpenAI-powered features
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/ai/narrative")
async def get_market_narrative():
    """AI-generated market narrative — what's happening right now in plain English."""
    try:
        from src.ai.narrator import generate_narrative
        from core.data_service import get_latest_price
        from core.market_clock import classify_session

        prices = {inst: get_latest_price(inst) for inst in ["ES", "NQ", "GC"]}
        regimes = {}
        # Try to get regimes from instrument states
        if INSTRUMENT_STATES_PATH.exists():
            data = json.loads(INSTRUMENT_STATES_PATH.read_text())
            if not isinstance(data, list):
                for inst_data in data.get("instruments", []):
                    regimes[inst_data.get("instrument", "")] = inst_data.get("regime", "UNKNOWN")

        # Get daily stats
        try:
            scorecard = json.loads((await get_daily_scorecard()).body)
            daily_pnl = scorecard.get("net_pnl", 0)
            trades_today = scorecard.get("trades_today", 0)
            open_positions = scorecard.get("open_positions", 0)
        except Exception:
            daily_pnl = 0
            trades_today = 0
            open_positions = 0

        narrative = generate_narrative(
            prices=prices, regimes=regimes, session=classify_session(),
            daily_pnl=daily_pnl, trades_today=trades_today, open_positions=open_positions,
        )
        return JSONResponse(content={"narrative": narrative})
    except Exception as e:
        logger.exception("Error in /api/ai/narrative")
        return JSONResponse(content={"narrative": "Market data loading..."})


@app.post("/api/ai/ask")
async def ask_ai_endpoint(request: Request):
    """Chat with the AI about the trading system."""
    try:
        from src.ai.explainer import ask_ai

        body = await request.json()
        question = body.get("question", "")
        if not question:
            return JSONResponse(content={"answer": "Please ask a question."})

        # Build context from current state
        context_parts = []
        try:
            scorecard = json.loads((await get_daily_scorecard()).body)
            context_parts.append(f"Today: {scorecard.get('trades_today', 0)} trades, P&L ${scorecard.get('net_pnl', 0):.0f}")
            context_parts.append(f"Account equity: ${scorecard.get('account_equity', 50000):.0f}")
        except Exception:
            pass

        context = "\n".join(context_parts)
        answer = ask_ai(question, context=context)
        return JSONResponse(content={"answer": answer})
    except Exception as e:
        logger.exception("Error in /api/ai/ask")
        return JSONResponse(content={"answer": "AI unavailable right now. Try again in a moment."})


# ═══════════════════════════════════════════════════════════════════════
#  Projects API (cross-project ingest — mirrors QQQBot)
# ═══════════════════════════════════════════════════════════════════════

@app.post("/api/projects/ingest/{project}")
async def ingest_project_data(project: str, request: Request):
    """Ingest trades/signals/snapshot/heartbeat from a remote project.

    Requires X-API-Key header matching DASHBOARD_API_KEY env var.
    """
    _require_api_key(request)
    try:
        payload = await request.json()
        db = _get_analytics_db()
        counts = db.ingest_project_data(project, payload)
        return JSONResponse(content={
            "status": "ok",
            "project": project,
            "ingested": counts,
        })
    except HTTPException:
        raise
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    except Exception as e:
        logger.exception("Error ingesting data for project %s", project)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/projects/status")
async def get_all_project_status():
    """Summary for all projects from analytics.db."""
    try:
        db = _get_analytics_db()
        statuses = db.get_project_status()
        return JSONResponse(content=statuses)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/projects/status")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/projects/status/{project}")
async def get_project_status(project: str):
    """Single project status from analytics.db."""
    try:
        db = _get_analytics_db()
        statuses = db.get_project_status(project=project)
        if not statuses:
            raise HTTPException(status_code=404, detail=f"No data for project '{project}'")
        return JSONResponse(content=statuses[0])
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/projects/status/%s", project)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/projects/health")
async def get_project_health():
    """Heartbeat status per project from analytics.db."""
    try:
        db = _get_analytics_db()
        health = db.get_project_health()
        return JSONResponse(content=health)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/projects/health")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/projects/trades")
async def get_project_trades(
    project: Optional[str] = Query(None, description="Filter by project name"),
    limit: int = Query(50, ge=1, le=500),
):
    """Cross-project trades from analytics.db."""
    try:
        db = _get_analytics_db()
        trades = db.get_project_trades(project=project, limit=limit)
        return JSONResponse(content=trades)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/projects/trades")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/projects/signals")
async def get_project_signals(
    project: Optional[str] = Query(None, description="Filter by project name"),
    limit: int = Query(50, ge=1, le=500),
):
    """Cross-project signals from analytics.db."""
    try:
        db = _get_analytics_db()
        signals = db.get_project_signals(project=project, limit=limit)
        return JSONResponse(content=signals)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/projects/signals")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/projects/snapshots")
async def get_project_snapshots(
    project: Optional[str] = Query(None, description="Filter by project name"),
    limit: int = Query(50, ge=1, le=500),
):
    """Cross-project P&L snapshots from analytics.db."""
    try:
        db = _get_analytics_db()
        snapshots = db.get_project_snapshots(project=project, limit=limit)
        return JSONResponse(content=snapshots)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in /api/projects/snapshots")
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════
#  System Health
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/system-health")
async def get_system_health():
    """CPU, memory, disk, DB file sizes."""
    health: dict[str, Any] = {}

    # CPU + Memory via psutil (preferred) or /proc (fallback)
    try:
        import psutil
        health["cpu_percent"] = psutil.cpu_percent(interval=0.5)
        mem = psutil.virtual_memory()
        health["memory"] = {
            "total_gb": round(mem.total / (1024 ** 3), 2),
            "used_gb": round(mem.used / (1024 ** 3), 2),
            "percent": mem.percent,
        }
        disk = psutil.disk_usage(str(PROJECT_ROOT))
        health["disk"] = {
            "total_gb": round(disk.total / (1024 ** 3), 2),
            "used_gb": round(disk.used / (1024 ** 3), 2),
            "free_gb": round(disk.free / (1024 ** 3), 2),
            "percent": disk.percent,
        }
    except ImportError:
        # Fallback to /proc
        try:
            with open("/proc/loadavg") as f:
                parts = f.read().strip().split()
                health["load_avg_1m"] = float(parts[0])
                health["load_avg_5m"] = float(parts[1])
                health["load_avg_15m"] = float(parts[2])
        except Exception:
            health["cpu"] = "unavailable (install psutil)"
        try:
            with open("/proc/meminfo") as f:
                meminfo = {}
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        key = parts[0].strip()
                        val = parts[1].strip().split()[0]
                        meminfo[key] = int(val)  # kB
                total = meminfo.get("MemTotal", 0)
                available = meminfo.get("MemAvailable", 0)
                health["memory"] = {
                    "total_gb": round(total / (1024 ** 2), 2),
                    "available_gb": round(available / (1024 ** 2), 2),
                    "percent": round((1 - available / total) * 100, 1) if total else 0,
                }
        except Exception:
            health["memory"] = "unavailable"

    # DB file sizes
    db_files: dict[str, str] = {}
    analytics_db = PROJECT_ROOT / "data" / "analytics.db"
    if analytics_db.exists():
        size_mb = analytics_db.stat().st_size / (1024 * 1024)
        db_files["analytics.db"] = f"{size_mb:.2f} MB"

    # Sim files total size
    if SIMS_DIR.exists():
        total_sim_size = sum(f.stat().st_size for f in SIMS_DIR.glob("SIM*.json"))
        db_files["sims_total"] = f"{total_sim_size / 1024:.1f} KB"

    health["db_files"] = db_files

    # Sim count
    if SIMS_DIR.exists():
        health["sim_files"] = len(list(SIMS_DIR.glob("SIM*.json")))
    else:
        health["sim_files"] = 0

    health["server_uptime_seconds"] = round(
        (datetime.now(timezone.utc) - datetime.fromisoformat(_STARTED_AT)).total_seconds(), 1
    )

    return JSONResponse(content=health)


# ═══════════════════════════════════════════════════════════════════════
#  Analysis endpoints  (Phase 9-10 — Bayesian, HMM, Transitions, MC)
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/analysis/bayesian")
async def get_bayesian_estimates():
    """Bayesian win rate credible intervals per setup from the last backtest."""
    try:
        from scripts.run_analysis import parse_backtest_report
        from analysis.bayesian import estimate_all_setups

        bt_path = PROJECT_ROOT / "reports" / "backtest_results.md"
        setups, _ = parse_backtest_report(bt_path)
        if not setups:
            return JSONResponse(content={"available": False})

        setup_data = {s.name: {"wins": s.wins, "losses": s.losses} for s in setups}
        estimators = estimate_all_setups(setup_data)

        result = []
        for name, bwr in sorted(estimators.items(), key=lambda x: -x[1].posterior_mean()):
            ci = bwr.credible_interval()
            result.append({
                "setup": name,
                "n_trades": bwr.n_trades,
                "freq_win_rate": round(bwr._n_wins / bwr.n_trades * 100, 1) if bwr.n_trades > 0 else 0,
                "posterior_mean": round(bwr.posterior_mean() * 100, 1),
                "ci_lo": round(ci[0] * 100, 1),
                "ci_hi": round(ci[1] * 100, 1),
                "prob_above_40pct": round(bwr.probability_above(0.40) * 100, 1),
                "prob_above_50pct": round(bwr.probability_above(0.50) * 100, 1),
            })

        return JSONResponse(content={"available": True, "estimates": result})
    except Exception as e:
        logger.exception("Error in /api/analysis/bayesian")
        return JSONResponse(content={"available": False, "error": str(e)})


@app.get("/api/analysis/regime")
async def get_regime_status():
    """Current HMM regime classification for ES, NQ, GC."""
    try:
        import pandas as pd
        from analysis.markov import RegimeHMM
        from zoneinfo import ZoneInfo

        ET = ZoneInfo("US/Eastern")
        regimes = {}

        for inst in ["ES", "NQ", "GC"]:
            # Prefer 5m CSV (more history for HMM training)
            csv_path = PROJECT_ROOT / "data" / "historical" / f"{inst.lower()}_5min.csv"
            parquet_path = PROJECT_ROOT / "data" / "historical" / f"{inst.lower()}_1min.parquet"

            df = None
            if csv_path.exists():
                df = pd.read_csv(csv_path, index_col=0)
                df.columns = [c.lower() for c in df.columns]
            elif parquet_path.exists():
                df = pd.read_parquet(parquet_path, engine="pyarrow")
                df.columns = [c.lower() for c in df.columns]

            if df is None or df.empty or "close" not in df.columns:
                regimes[inst] = {"regime": "UNKNOWN", "persistence_bars": 0}
                continue

            prices = df["close"].dropna()
            hmm = RegimeHMM(n_states=3)
            hmm.fit(prices)

            if hmm._fitted:
                current = hmm.predict_current(prices)
                persistence = hmm.regime_persistence()
                tm = hmm.transition_matrix()
                # Probability of staying in current regime
                stay_prob = 0.0
                if tm is not None and current in tm.index:
                    stay_prob = float(tm.loc[current, current])

                regimes[inst] = {
                    "regime": current,
                    "persistence_bars": persistence.get(current, 0),
                    "stay_probability": round(stay_prob * 100, 1),
                    "all_persistence": persistence,
                }
            else:
                regimes[inst] = {"regime": "UNKNOWN", "persistence_bars": 0}

        return JSONResponse(content={"available": True, "regimes": regimes})
    except Exception as e:
        logger.exception("Error in /api/analysis/regime")
        return JSONResponse(content={"available": False, "error": str(e)})


@app.get("/api/analysis/transitions")
async def get_setup_transitions(setup: str = Query(None, description="Filter by current setup")):
    """Setup-to-setup transition probabilities (next likely setup after current)."""
    try:
        from scripts.run_analysis import parse_backtest_report
        from analysis.transitions import SetupTransitionMatrix
        import numpy as np

        bt_path = PROJECT_ROOT / "reports" / "backtest_results.md"
        setups, _ = parse_backtest_report(bt_path)
        if not setups:
            return JSONResponse(content={"available": False})

        signal_sequence: list[str] = []
        for s in setups:
            signal_sequence.extend([s.name] * s.signals)
        rng = np.random.default_rng(42)
        rng.shuffle(signal_sequence)

        stm = SetupTransitionMatrix()
        stm.fit(signal_sequence)

        if setup:
            top = stm.top_next_setups(setup, n=5)
            return JSONResponse(content={
                "available": True,
                "current_setup": setup,
                "next_likely": [{"setup": s, "probability": round(p * 100, 1)} for s, p in top],
            })

        # Return top transitions for all setups
        all_next: dict[str, list] = {}
        for s in stm._setups:
            top = stm.top_next_setups(s, n=3)
            all_next[s] = [{"setup": ns, "probability": round(p * 100, 1)} for ns, p in top]

        sig = stm.significant_transitions()
        significant = sig.head(15).to_dict("records") if not sig.empty else []

        return JSONResponse(content={
            "available": True,
            "all_transitions": all_next,
            "significant_transitions": significant,
        })
    except Exception as e:
        logger.exception("Error in /api/analysis/transitions")
        return JSONResponse(content={"available": False, "error": str(e)})


@app.get("/api/analysis/monte-carlo/envelope")
async def get_mc_envelope():
    """Monte Carlo equity envelope (percentile bands) for chart overlay."""
    try:
        from scripts.run_analysis import parse_backtest_report
        from analysis.monte_carlo import run_monte_carlo

        bt_path = PROJECT_ROOT / "reports" / "backtest_results.md"
        _, all_pnls = parse_backtest_report(bt_path)
        if not all_pnls:
            return JSONResponse(content={"available": False})

        result = run_monte_carlo(
            trade_pnls=all_pnls,
            n_paths=5_000,
            n_trades=60,
            starting_equity=50_000.0,
            drawdown_floor=47_500.0,
            seed=42,
        )

        import numpy as np

        # Sample up to 60 points along the path
        paths = result.equity_paths  # (n_paths, 61)
        trade_indices = list(range(61))

        envelope = {
            "trade_indices": trade_indices,
            "p5": [round(float(np.percentile(paths[:, i], 5)), 2) for i in trade_indices],
            "p25": [round(float(np.percentile(paths[:, i], 25)), 2) for i in trade_indices],
            "p50": [round(float(np.percentile(paths[:, i], 50)), 2) for i in trade_indices],
            "p75": [round(float(np.percentile(paths[:, i], 75)), 2) for i in trade_indices],
            "p95": [round(float(np.percentile(paths[:, i], 95)), 2) for i in trade_indices],
            "ruin_floor": 47_500.0,
            "starting_equity": 50_000.0,
            "ruin_probability": round(result.ruin_probability() * 100, 2),
            "payout_eligibility": round(result.payout_eligibility_pct() * 100, 1),
            "median_pnl": round(result.median_pnl(), 2),
        }
        return JSONResponse(content={"available": True, "envelope": envelope})
    except Exception as e:
        logger.exception("Error in /api/analysis/monte-carlo/envelope")
        return JSONResponse(content={"available": False, "error": str(e)})


@app.get("/api/analysis/scalping")
async def get_scalping_results():
    """MOMENTUM_SCALPING 1m dedicated backtest results."""
    try:
        scalp_path = PROJECT_ROOT / "reports" / "backtest_scalping_1m.md"
        if not scalp_path.exists():
            return JSONResponse(content={"available": False,
                                         "note": "Run scripts/backtest_scalping_1m.py first"})

        import re
        text = scalp_path.read_text()

        def _ex(pattern, default="0"):
            m = re.search(pattern, text)
            return m.group(1) if m else default

        total = int(_ex(r"Total trades: (\d+)"))
        wr = float(_ex(r"Win rate: ([\d.]+)%"))
        net_pnl = float(_ex(r"Net P&L: \$([\d.-]+)"))
        avg_win = float(_ex(r"Avg win: \$([\d.-]+)"))
        avg_loss = float(_ex(r"Avg loss: \$([\d.-]+)"))
        pf = float(_ex(r"Profit factor: ([\d.]+)"))

        # Per-instrument
        instruments = []
        for m in re.finditer(
            r"\*\*(\w+)\*\*: (\d+) trades, ([\d.]+)% WR, P&L \$([\d.-]+), PF ([\d.]+)",
            text,
        ):
            instruments.append({
                "instrument": m.group(1),
                "trades": int(m.group(2)),
                "win_rate": float(m.group(3)),
                "net_pnl": float(m.group(4)),
                "profit_factor": float(m.group(5)),
            })

        return JSONResponse(content={
            "available": True,
            "timeframe": "1m",
            "note": "MOMENTUM_SCALPING on 1m bars — 20 days of data (live-evaluation mode)",
            "total_trades": total,
            "win_rate": wr,
            "net_pnl": net_pnl,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": pf,
            "instruments": instruments,
            "status": "under_evaluation" if pf < 1.3 else "profitable",
        })
    except Exception as e:
        logger.exception("Error in /api/analysis/scalping")
        return JSONResponse(content={"available": False, "error": str(e)})


# ═══════════════════════════════════════════════════════════════
# Phase 7: New analysis & trades API endpoints
# ═══════════════════════════════════════════════════════════════

def _get_backtest_results_db():
    """Lazy-load BacktestResultsDB."""
    try:
        from analysis.backtest_db import BacktestResultsDB
        return BacktestResultsDB()
    except Exception:
        return None


@app.get("/api/trades/calendar")
async def get_trades_calendar(months: int = 3):
    """Trades grouped by date for the calendar view.

    Merges BOTH sim JSON trades and backtest DB trades.
    """
    try:
        from collections import defaultdict
        from zoneinfo import ZoneInfo
        et = ZoneInfo("US/Eastern")
        days: dict = defaultdict(lambda: {"pnl": 0, "trades": 0, "wins": 0, "losses": 0})

        # ── Source 1: Live sim JSON trades ────────────────────
        try:
            sims = _load_all_sim_jsons()
            for sim_data in sims:
                for trade in sim_data.get("trade_log", []):
                    exit_time_str = trade.get("exit_time")
                    if not exit_time_str:
                        continue
                    try:
                        exit_dt = datetime.fromisoformat(exit_time_str)
                        day = exit_dt.astimezone(et).strftime("%Y-%m-%d")
                        pnl = trade.get("realized_pnl_dollars", trade.get("pnl", 0))
                        days[day]["pnl"] += pnl
                        days[day]["trades"] += 1
                        if pnl > 0:
                            days[day]["wins"] += 1
                        else:
                            days[day]["losses"] += 1
                    except (ValueError, TypeError):
                        continue
        except Exception:
            logger.debug("Failed to load sim trades for calendar")

        # ── Source 2: Backtest DB trades ──────────────────────
        # DISABLED: backtest DB trades from old run have wrong exit logic and
        # dilute the real sim trade P&L shown in the calendar. Sim JSON is the
        # source of truth for live/recent trade results.
        # try:
        #     db = _get_backtest_results_db()
        #     if db is not None:
        #         latest = db.get_latest_run()
        #         if latest:
        #             bt_trades = db.get_run_trades(latest["run_id"])
        #             for t in bt_trades:
        #                 day = t.get("entry_time", "")[:10]
        #                 if not day:
        #                     continue
        #                 pnl = t.get("pnl", 0)
        #                 days[day]["pnl"] += pnl
        #                 days[day]["trades"] += 1
        #                 if pnl > 0:
        #                     days[day]["wins"] += 1
        #                 else:
        #                     days[day]["losses"] += 1
        # except Exception:
        #     logger.debug("Failed to load backtest trades for calendar")

        # Add win rate + round PnL
        for d in days.values():
            d["win_rate"] = d["wins"] / d["trades"] if d["trades"] > 0 else 0
            d["pnl"] = round(d["pnl"], 2)

        return JSONResponse(content={"days": dict(days)})
    except Exception as e:
        logger.exception("Error in /api/trades/calendar")
        return JSONResponse(content={"days": {}, "error": str(e)})


@app.get("/api/trades/by-date/{date}")
async def get_trades_by_date(date: str):
    """Get all trades for a specific date.

    Merges from TWO sources:
    1. Live sim trades (from SIM JSON files) — today's and recent trades
    2. Backtest trades (from backtest_results.db) — historical analysis
    """
    try:
        from zoneinfo import ZoneInfo
        et = ZoneInfo("US/Eastern")
        day_trades: list[dict] = []

        # ── Source 1: Live sim JSON trades ────────────────────
        try:
            sims = _load_all_sim_jsons()
            for sim_data in sims:
                sim_id = sim_data.get("sim_id", "")
                for trade in sim_data.get("trade_log", []):
                    exit_time_str = trade.get("exit_time")
                    if not exit_time_str:
                        continue
                    try:
                        exit_dt = datetime.fromisoformat(exit_time_str)
                        trade_date = exit_dt.astimezone(et).strftime("%Y-%m-%d")
                        if trade_date == date:
                            t = dict(trade)
                            t["source"] = "sim"
                            t["sim_id"] = sim_id
                            t.setdefault("strategy", t.get("signal_mode", ""))
                            t.setdefault("instrument", t.get("instrument", ""))
                            t.setdefault("direction", t.get("direction", ""))
                            # Prefer realized_pnl_dollars (sim source of truth) over legacy pnl field
                            t["pnl"] = t.get("realized_pnl_dollars") if t.get("realized_pnl_dollars") is not None else t.get("pnl", 0)
                            # Compute R multiple if not already present
                            if "r_multiple" not in t:
                                risk = t.get("initial_risk_dollars") or t.get("risk_dollars")
                                if risk and risk != 0:
                                    t["r_multiple"] = round(t["pnl"] / risk, 2)
                                else:
                                    t["r_multiple"] = 0.0
                            day_trades.append(t)
                    except (ValueError, TypeError):
                        continue
        except Exception:
            logger.debug("Failed to load sim trades for date %s", date)

        # ── Source 2: Backtest DB trades ──────────────────────
        # DISABLED: backtest DB trades from old run have wrong exit logic/P&L.
        # Sim JSON is the source of truth for the trades calendar and detail view.
        # try:
        #     db = _get_backtest_results_db()
        #     if db is not None:
        #         latest = db.get_latest_run()
        #         if latest:
        #             bt_trades = db.get_run_trades(latest["run_id"])
        #             for t in bt_trades:
        #                 if t.get("entry_time", "").startswith(date):
        #                     t["source"] = "backtest"
        #                     day_trades.append(t)
        # except Exception:
        #     logger.debug("Failed to load backtest trades for date %s", date)

        # Sort by time
        day_trades.sort(key=lambda t: t.get("exit_time") or t.get("entry_time") or "", reverse=True)

        # Summary
        pnl = sum(t.get("pnl", 0) for t in day_trades)
        wins = sum(1 for t in day_trades if t.get("pnl", 0) > 0)

        return JSONResponse(content={
            "date": date,
            "trades": day_trades,
            "summary": {
                "total": len(day_trades),
                "wins": wins,
                "losses": len(day_trades) - wins,
                "pnl": round(pnl, 2),
                "win_rate": round(wins / len(day_trades), 3) if day_trades else 0,
            },
        })
    except Exception as e:
        logger.exception("Error in /api/trades/by-date")
        return JSONResponse(content={"trades": [], "error": str(e)})


@app.get("/api/analysis/accuracy")
async def get_model_accuracy():
    """Model accuracy report from the prediction tracker."""
    try:
        db = _get_backtest_results_db()
        if db is None:
            return JSONResponse(content={"models": {}, "health": "UNKNOWN"})

        from analysis.accuracy_tracker import PredictionAccuracyTracker
        tracker = PredictionAccuracyTracker(db)
        report = tracker.get_accuracy_report()
        health = tracker.get_system_health()

        return JSONResponse(content={
            "models": report,
            "health": health,
        })
    except Exception as e:
        logger.exception("Error in /api/analysis/accuracy")
        return JSONResponse(content={"models": {}, "health": "UNKNOWN", "error": str(e)})


@app.get("/api/analysis/trade-markov")
async def get_trade_markov():
    """Trade outcome Markov chain data (cached 60s)."""
    cached = _cached("trade_markov", 60)
    if cached is not None:
        return JSONResponse(content=cached)
    try:
        db = _get_backtest_results_db()
        if db is None:
            return JSONResponse(content={"models": {}})

        from analysis.trade_markov import build_from_backtest
        latest = db.get_latest_run()
        if not latest:
            return JSONResponse(content={"models": {}})

        models = build_from_backtest(latest["run_id"], db, persist=False)
        result = {}
        trades = db.get_run_trades(latest["run_id"])
        recent = [t["pnl"] > 0 for t in trades[-5:]] if trades else []
        for key, model in models.items():
            summary = model.summary()
            pred = model.predict_next(recent)
            summary["prediction"] = pred
            result[key] = summary

        data = {"models": result, "run_id": latest["run_id"]}
        return JSONResponse(content=_set_cache("trade_markov", data))
    except Exception as e:
        logger.exception("Error in /api/analysis/trade-markov")
        return JSONResponse(content={"models": {}, "error": str(e)})


@app.get("/api/analysis/ensemble-config")
async def get_ensemble_config():
    """Ensemble model configuration and weights (cached 120s)."""
    cached = _cached("ensemble_config", 120)
    if cached is not None:
        return JSONResponse(content=cached)
    try:
        db = _get_backtest_results_db()
        if db is None:
            return JSONResponse(content={"available": False})

        from analysis.ensemble_predictor import EnsemblePredictor
        latest = db.get_latest_run()
        if not latest:
            return JSONResponse(content={"available": False})

        ep = EnsemblePredictor()
        ep.load_models(latest["run_id"], db)

        data = {
            "available": True,
            "weights": ep.weights,
            "bayesian_count": len(ep._bayesian_estimates),
            "markov_count": len(ep._markov_models),
            "mc_count": len(ep._mc_results),
            "recent_outcomes": len(ep._recent_outcomes),
        }
        return JSONResponse(content=_set_cache("ensemble_config", data))
    except Exception as e:
        logger.exception("Error in /api/analysis/ensemble-config")
        return JSONResponse(content={"available": False, "error": str(e)})


@app.get("/api/analysis/range-predictions")
async def get_range_predictions():
    """Current and historical price range predictions."""
    try:
        db = _get_backtest_results_db()
        if db is None:
            return JSONResponse(content={"predictions": [], "accuracy": {}})

        conn = db._connect()
        try:
            # Latest unresolved predictions (current session)
            current = conn.execute(
                """SELECT * FROM price_range_predictions
                   WHERE resolved_at IS NULL
                   ORDER BY created_at DESC LIMIT 3"""
            ).fetchall()

            # Recent resolved predictions
            recent = conn.execute(
                """SELECT * FROM price_range_predictions
                   WHERE resolved_at IS NOT NULL
                   ORDER BY created_at DESC LIMIT 10"""
            ).fetchall()

            # Accuracy summary
            from analysis.accuracy_tracker import PriceRangePredictor
            rp = PriceRangePredictor(db)
            accuracy = rp.get_historical_accuracy()

            return JSONResponse(content={
                "current": [dict(r) for r in current],
                "recent": [dict(r) for r in recent],
                "accuracy": accuracy,
            })
        finally:
            conn.close()
    except Exception as e:
        logger.exception("Error in /api/analysis/range-predictions")
        return JSONResponse(content={"predictions": [], "error": str(e)})


@app.get("/api/analysis/system-audit")
async def get_system_audit():
    """Latest system audit report (CALIBRATING if < 50 live trades)."""
    cached = _cached("system_audit", 60)
    if cached is not None:
        return JSONResponse(content=cached)
    try:
        db = _get_backtest_results_db()
        if db is None:
            return JSONResponse(content={"health": {"status": "UNKNOWN", "details": "No analysis DB"}})

        from analysis.system_audit import SystemAudit
        audit = SystemAudit(db)
        health = audit.get_system_health()
        recent = audit.get_recent_reports(limit=7)

        # If < 50 live trades, show CALIBRATING instead of CAUTION
        # The brain needs live data to calibrate properly
        conn = db._connect()
        try:
            live_count = conn.execute(
                "SELECT COUNT(*) FROM prediction_accuracy WHERE was_correct IS NOT NULL"
            ).fetchone()[0]
        finally:
            conn.close()

        if live_count < 50 and health.get("status") == "CAUTION":
            health = {
                "status": "CALIBRATING",
                "details": f"Collecting data ({live_count}/50 predictions) — models will self-assess after 50 trades",
            }

        data = {"health": health, "recent_reports": recent, "prediction_count": live_count}
        return JSONResponse(content=_set_cache("system_audit", data))
    except Exception as e:
        logger.exception("Error in /api/analysis/system-audit")
        return JSONResponse(content={"health": {"status": "UNKNOWN"}, "error": str(e)})


@app.get("/api/analysis/backtest-summary")
async def get_backtest_summary():
    """Per-strategy backtest summary from the universal backtester (cached 120s)."""
    cached = _cached("backtest_summary", 120)
    if cached is not None:
        return JSONResponse(content=cached)
    try:
        db = _get_backtest_results_db()
        if db is None:
            return JSONResponse(content={"strategies": []})

        latest = db.get_latest_run()
        if not latest:
            return JSONResponse(content={"strategies": []})

        # Whether ANY out-of-sample (walk-forward) run exists — the frontend
        # uses this to gate CERTIFIED verdicts. None today = the latest run is
        # in-sample/combined and must be labelled, never certified.
        clean_run = db.get_latest_clean_run()
        latest_is_oos = bool(latest.get("is_walk_forward"))

        summaries = db.get_run_summaries(latest["run_id"])

        # Group by strategy
        from collections import defaultdict
        strat_data: dict = defaultdict(lambda: {"instruments": [], "enabled": False})

        # ORB is the only OUT-OF-SAMPLE-validated edge (6/6 walk-forward).
        # FAIR_VALUE_GAP was removed: its sky-high in-sample PF is the leakage
        # signature, not an endorsement to enable it.
        eval_enabled = {"ORB", "LEVEL_BREAK", "INVERSE_FVG", "FVG_REBALANCE"}

        for s in summaries:
            strat = s["strategy"]
            strat_data[strat]["name"] = strat
            strat_data[strat]["enabled"] = strat in eval_enabled
            strat_data[strat]["instruments"].append({
                "instrument": s["instrument"],
                "sample_type": s["sample_type"],
                "total_trades": s["total_trades"],
                "win_rate": s["win_rate"],
                "profit_factor": s["profit_factor"],
                "sharpe": s["sharpe"],
                "net_profit": s["net_profit"],
                "max_drawdown": s["max_drawdown"],
                "max_consecutive_losses": s["max_consecutive_losses"],
            })

        # Add Bayesian estimates
        bay_rows = db.get_bayesian_estimates(latest["run_id"])
        bay_by_strat: dict = defaultdict(list)
        for b in bay_rows:
            bay_by_strat[b["strategy"]].append({
                "instrument": b.get("instrument"),
                "session": b.get("session"),
                "posterior_mean": b["posterior_mean"],
                "ci90_lower": b["ci90_lower"],
                "ci90_upper": b["ci90_upper"],
                "prob_above_50": b["prob_above_50"],
                "n_trades": b["n_trades"],
            })

        for strat in strat_data:
            strat_data[strat]["bayesian"] = bay_by_strat.get(strat, [])

        # Add MC results
        mc_rows = db.get_mc_results(latest["run_id"])
        mc_by_config = {r["config_name"]: r for r in mc_rows}

        data = {
            "run_id": latest["run_id"],
            "run_timestamp": latest["run_timestamp"],
            "strategies": list(strat_data.values()),
            "monte_carlo": mc_by_config,
            "eval_enabled": sorted(eval_enabled),
            "latest_is_oos": latest_is_oos,
            "clean_run_available": clean_run is not None,
        }
        return JSONResponse(content=_set_cache("backtest_summary", data))
    except Exception as e:
        logger.exception("Error in /api/analysis/backtest-summary")
        return JSONResponse(content={"strategies": [], "error": str(e)})


# ═══════════════════════════════════════════════════════════════════════
#  Paper Engine Results
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/paper-trades")
async def get_paper_trades():
    """Return paper engine trade results.

    Priority:
      1. Read from data/paper_trades.db (table: paper_trades) if it exists.
      2. Fall back to SIM*.json trade_log entries when mode=paper.
      3. If neither has data, return empty state with mode indicator.
    """
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    et = ZoneInfo("US/Eastern")
    today_str = datetime.now(et).strftime("%Y-%m-%d")
    week_start = (datetime.now(et) - timedelta(days=datetime.now(et).weekday())).strftime("%Y-%m-%d")

    # ── Load execution mode from config ──────────────────────────────────
    exec_mode = "manual"
    try:
        import yaml
        exec_cfg_path = PROJECT_ROOT / "config" / "execution.yaml"
        if exec_cfg_path.exists():
            cfg = yaml.safe_load(exec_cfg_path.read_text()) or {}
            exec_mode = cfg.get("execution", {}).get("mode", "manual")
    except Exception:
        pass

    # ── Attempt 1: paper_trades.db ───────────────────────────────────────
    paper_db_path = PROJECT_ROOT / "data" / "paper_trades.db"
    trades: list[dict] = []
    source = "none"

    if paper_db_path.exists():
        try:
            import sqlite3
            conn = sqlite3.connect(str(paper_db_path))
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM paper_trades ORDER BY exit_time DESC LIMIT 200"
            ).fetchall()
            conn.close()
            trades = [dict(r) for r in rows]
            source = "paper_db"
        except Exception as e:
            logger.warning("paper_trades.db read failed: %s", e)

    # ── Attempt 2: SIM*.json trade_log fallback ──────────────────────────
    if not trades:
        sims = _load_all_sim_jsons()
        for sim_data in sims:
            for t in sim_data.get("trade_log", []):
                if exec_mode == "paper" or t.get("signal_mode", "") == "paper":
                    trades.append(t)
        if trades:
            source = "sim_json"

    # ── Helpers ──────────────────────────────────────────────────────────
    def _day_of(t: dict) -> str:
        raw = t.get("exit_time") or t.get("closed_at") or ""
        if not raw:
            return ""
        try:
            return datetime.fromisoformat(raw).astimezone(et).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            return ""

    def _pnl(t: dict) -> float:
        return float(t.get("realized_pnl_dollars") or t.get("pnl") or 0.0)

    def _stats(subset: list[dict]) -> dict:
        n = len(subset)
        total_pnl = sum(_pnl(t) for t in subset)
        wins = sum(1 for t in subset if _pnl(t) > 0)
        wr = round(wins / n * 100, 1) if n > 0 else 0.0
        return {"trades": n, "pnl": round(total_pnl, 2), "win_rate": wr}

    today_trades = [t for t in trades if _day_of(t) == today_str]
    week_trades  = [t for t in trades if _day_of(t) >= week_start]

    summary = {
        "today":     _stats(today_trades),
        "this_week": _stats(week_trades),
        "total":     _stats(trades),
    }

    # ── Recent 20 trades for display ─────────────────────────────────────
    def _fmt_trade(t: dict) -> dict:
        pnl     = _pnl(t)
        entry_t = t.get("entry_time") or t.get("opened_at") or ""
        exit_t  = t.get("exit_time")  or t.get("closed_at") or ""
        dur = ""
        if entry_t and exit_t:
            try:
                diff = datetime.fromisoformat(exit_t) - datetime.fromisoformat(entry_t)
                mins = int(diff.total_seconds() / 60)
                dur = f"{mins} min"
            except Exception:
                pass
        return {
            "instrument":  t.get("instrument", ""),
            "direction":   t.get("direction", ""),
            "entry_price": float(t.get("entry_price") or 0),
            "exit_price":  float(t.get("exit_price") or t.get("target_price") or 0),
            "pnl":         round(pnl, 2),
            "win":         pnl > 0,
            "duration":    dur,
            "strategy":    t.get("signal_mode") or t.get("strategy") or "",
            "exit_time":   exit_t,
        }

    recent = [_fmt_trade(t) for t in trades[:20]]

    return JSONResponse(content={
        "source":    source,
        "exec_mode": exec_mode,
        "summary":   summary,
        "recent":    recent,
        "has_data":  len(trades) > 0,
    })


# ═══════════════════════════════════════════════════════════════════════
#  Task 3d: Strategy Performance Heatmap
# ═══════════════════════════════════════════════════════════════════════

def _session_bucket(hour_et: int) -> str:
    """Map an ET hour (0-23) to a session bucket name."""
    if hour_et >= 18 or hour_et < 2:
        return "Asia"
    elif hour_et < 7:
        return "London"
    elif hour_et < 12:
        return "NY Open"
    elif hour_et < 16:
        return "NY PM"
    else:
        return "After Hours"


@app.get("/api/performance/heatmap")
async def get_strategy_heatmap():
    """Return per-strategy win/loss counts broken down by session bucket."""
    cached = _cached("perf_heatmap", 300.0)
    if cached is not None:
        return JSONResponse(content=cached)

    try:
        from zoneinfo import ZoneInfo
        ET = ZoneInfo("US/Eastern")
    except Exception:
        ET = None

    SESSIONS = ["Asia", "London", "NY Open", "NY PM", "After Hours"]
    # strat -> session -> {wins, losses}
    stats: dict[str, dict[str, dict[str, int]]] = {}

    for sim in _load_all_sim_jsons():
        for trade in sim.get("trade_log", []):
            strategy = trade.get("signal_mode") or trade.get("strategy") or "UNKNOWN"
            pnl = trade.get("realized_pnl_dollars")
            if pnl is None:
                continue

            exit_time = trade.get("exit_time", "")
            bucket = "NY Open"  # default
            if exit_time and ET is not None:
                try:
                    from datetime import datetime
                    dt = datetime.fromisoformat(exit_time.replace("Z", "+00:00"))
                    dt_et = dt.astimezone(ET)
                    bucket = _session_bucket(dt_et.hour)
                except Exception:
                    pass

            if strategy not in stats:
                stats[strategy] = {s: {"wins": 0, "losses": 0} for s in SESSIONS}
            if bucket not in stats[strategy]:
                stats[strategy][bucket] = {"wins": 0, "losses": 0}

            if pnl > 0:
                stats[strategy][bucket]["wins"] += 1
            else:
                stats[strategy][bucket]["losses"] += 1

    rows = []
    for strategy, sessions in sorted(stats.items()):
        session_data: dict[str, Any] = {}
        for s in SESSIONS:
            cell = sessions.get(s, {"wins": 0, "losses": 0})
            total = cell["wins"] + cell["losses"]
            wr = round(cell["wins"] / total * 100) if total > 0 else None
            session_data[s] = {"wins": cell["wins"], "losses": cell["losses"], "wr": wr}
        rows.append({"strategy": strategy, "sessions": session_data})

    result = {"rows": rows}
    return JSONResponse(content=_set_cache("perf_heatmap", result))


# ═══════════════════════════════════════════════════════════════════════
#  Task 3f: OpenClaw Suggestions Panel
# ═══════════════════════════════════════════════════════════════════════

@app.get("/api/openclaw/suggestions")
async def get_openclaw_suggestions():
    """Return OpenClaw suggestions from DB or defaults if not installed."""
    cached = _cached("openclaw_suggestions", 60.0)
    if cached is not None:
        return JSONResponse(content=cached)

    db_path = PROJECT_ROOT / "data" / "openclaw_suggestions.db"
    suggestions = []

    if db_path.exists():
        try:
            import sqlite3
            con = sqlite3.connect(str(db_path))
            con.row_factory = sqlite3.Row
            cur = con.execute(
                "SELECT text, created_at, priority FROM suggestions ORDER BY created_at DESC LIMIT 20"
            )
            for row in cur.fetchall():
                suggestions.append({
                    "text": row["text"],
                    "created_at": row["created_at"] or "",
                    "priority": row["priority"] or "info",
                })
            con.close()
        except Exception as e:
            logger.warning("OpenClaw DB read failed: %s", e)

    if not suggestions:
        now_str = datetime.now(timezone.utc).isoformat()
        suggestions = [
            {"text": "OpenClaw not installed — run setup to enable browser automation", "created_at": now_str, "priority": "info"},
            {"text": "When enabled: TradingView alert monitoring, economic calendar scraping, dashboard testing", "created_at": now_str, "priority": "info"},
        ]

    result = {"suggestions": suggestions}
    return JSONResponse(content=_set_cache("openclaw_suggestions", result))


# ═══════════════════════════════════════════════════════════════════════
#  Task 3g: Enrichment Column Usage Tracking
# ═══════════════════════════════════════════════════════════════════════

_SIGNAL_METADATA_DDL = """
CREATE TABLE IF NOT EXISTS signal_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_time TEXT,
    instrument TEXT,
    strategy TEXT,
    direction TEXT,
    rvol REAL,
    cvd REAL,
    killzone TEXT,
    premium_discount TEXT,
    ict_confluence INTEGER,
    fvg_confluence INTEGER,
    structure_dir INTEGER,
    outcome TEXT,
    pnl REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""


@app.get("/api/enrichment/tracking")
async def get_enrichment_tracking():
    """Return current enrichment snapshot per instrument + signal_metadata table setup."""
    cached = _cached("enrichment_tracking", 60.0)
    if cached is not None:
        return JSONResponse(content=cached)

    # Ensure signal_metadata table exists in analytics.db
    analytics_db_path = PROJECT_ROOT / "data" / "analytics.db"
    if analytics_db_path.exists():
        try:
            import sqlite3
            con = sqlite3.connect(str(analytics_db_path))
            con.execute(_SIGNAL_METADATA_DDL)
            con.commit()
            con.close()
        except Exception as e:
            logger.warning("signal_metadata table creation failed: %s", e)

    # Read current enrichment from instrument_states.json
    enrichment_snapshot: dict[str, Any] = {}
    if INSTRUMENT_STATES_PATH.exists():
        try:
            states = json.loads(INSTRUMENT_STATES_PATH.read_text())
            enrichment_snapshot = states.get("enrichment", {})
        except Exception as e:
            logger.warning("instrument_states read failed: %s", e)

    # Build per-instrument enrichment summary
    instruments_summary: list[dict] = []
    for inst, enrich in enrichment_snapshot.items():
        if not isinstance(enrich, dict):
            continue
        rvol = enrich.get("rvol")
        cvd = enrich.get("cvd")
        ict = enrich.get("ict_confluence")
        ict_max = enrich.get("ict_max", 9)
        killzone = enrich.get("killzone") or enrich.get("session_tag") or ""
        instruments_summary.append({
            "instrument": inst,
            "rvol": round(rvol, 2) if rvol is not None else None,
            "cvd": round(cvd, 1) if cvd is not None else None,
            "ict_confluence": ict,
            "ict_max": ict_max,
            "killzone": killzone,
        })

    # Placeholder win-correlation: enrichment_at_signal not yet logged in trade_log
    result = {
        "instruments": instruments_summary,
        "correlation_note": "enrichment_at_signal not yet logged in trade_log — correlation data pending",
        "signal_metadata_table": "created",
    }
    return JSONResponse(content=_set_cache("enrichment_tracking", result))


@app.get("/api/explain")
def get_explain():
    """Why each signal fired (engine notes + score breakdown), why runs died,
    and an honest engine-dormancy status."""
    from dashboard import explain as explain_mod
    return JSONResponse(content=explain_mod.build())


@app.post("/api/chat")
async def chat(request: Request):
    """Dashboard assistant. Routes to the active ChatBackend (stub now, ABL later)."""
    from dashboard.chat import get_chat_backend

    try:
        body = await request.json()
    except Exception:
        body = {}
    question = (body or {}).get("question", "")
    if not question:
        return JSONResponse(content={"text": "Ask me something about the dashboard.", "backend": "stub"})

    context = _chat_context()
    try:
        ans = get_chat_backend().ask(question, context)
        return JSONResponse(content={"text": ans.text, "backend": ans.backend, "sources": ans.sources})
    except Exception:
        logger.exception("chat backend error")
        return JSONResponse(content={"text": "Assistant unavailable right now.", "backend": "error"})


def _chat_context() -> dict:
    """Live dashboard snapshot passed to the chat backend."""
    ctx: dict = {}
    try:
        states = json.loads(INSTRUMENT_STATES_PATH.read_text()) if INSTRUMENT_STATES_PATH.exists() else {}
        dd = states.get("drawdown", {}) if isinstance(states, dict) else {}
        ctx["dd_status"] = dd.get("status")
        ctx["dd_combined"] = dd.get("combined_pnl")
        ctx["account_equity"] = dd.get("equity")
    except Exception:
        pass
    try:  # code/UI digest so ABL can answer questions about the project itself
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ABL_DIGEST.md"), encoding="utf-8", errors="ignore") as _f:
            ctx["code_digest"] = _f.read()[:6000]
    except Exception:
        pass

    try:  # signal explainability + honest engine status (dashboard/explain.py)
        from dashboard import explain as explain_mod
        ctx["signal_explanations"] = explain_mod.chat_slice()
        ctx["explain_instructions"] = (
            "signal_explanations.engine_status says whether the signal engine is "
            "actually running — if dormant, SAY SO plainly; do not pretend signals "
            "are live. recent_entered_signals carry the engine's own 'why' notes "
            "(pattern, levels, R:R, regime) — use them verbatim for any "
            "why-did-it-take-this-trade question. run_postmortems hold the "
            "diagnosis for dead sim runs (why they lost money)."
        )
    except Exception:
        pass

    try:  # FinBERT headline sentiment per tracked topic
        from dashboard.sentiment import chat_summary
        line = chat_summary()
        if line:
            ctx["news_sentiment"] = line
    except Exception:
        pass

    try:  # MiroFish scenario sim one-liner (cache-only, never blocks chat)
        from dashboard.mirofish import chat_summary as _mf_summary
        _line = _mf_summary()
        if _line:
            ctx["mirofish_scenarios"] = _line
    except Exception:
        pass

    try:  # macro regime one-liner (FRED keyless, cached 6h)
        from dashboard.macro import macro_context_line
        ctx["macro_summary"] = macro_context_line()
    except Exception:
        pass

    try:  # trust ledger — how much the soft signal layers have EARNED
        from dashboard.trust import build as _trust_build
        ctx["signal_trust"] = _trust_build()["note"]
    except Exception:
        pass

    try:  # trade journal — live theses, post-mortems, lessons (#66-69)
        from dashboard import journal as _jrnl
        _jline = _jrnl.grounding_text()
        if _jline:
            ctx["trade_journal"] = _jline
            ctx["journal_instructions"] = (
                "trade_journal holds the project's own journal: open theses "
                "(why each position/pick should work), closed post-mortems "
                "(why it did or didn't), and distilled lessons. Quote these "
                "verbatim for any 'what did we learn' / 'why did we take "
                "this' question. The journal is observational only — it "
                "never sizes, blocks or places trades."
            )
    except Exception:
        pass

    try:  # strategy re-verification scoreboard (#70) — both systems
        from dashboard import scoreboard as _scb
        _sline = _scb.grounding_text()
        if _sline:
            ctx["strategy_scoreboard"] = _sline
    except Exception:
        pass

    try:  # live tape — Tradovate relay 1m series + minute-pattern read
        from dashboard.live_feed import chat_line
        _lt = chat_line()
        if _lt:
            ctx["live_tape"] = _lt
            ctx["live_tape_instructions"] = (
                "live_tape is the real-time broker feed (Tradovate relay) per "
                "symbol with a minute-by-minute pattern read (momentum runs, "
                "vol expansion, position in range). Use it for any what-is-"
                "price-doing-right-now question and when relating strategies "
                "to current conditions; trust it over delayed chart data. If "
                "it says 'delayed', the Tradovate tab is closed — say so."
            )
    except Exception:
        pass

    try:  # unified asset knowledge DB (specs + rolling stats, ~/assetdb)
        from dashboard.assetdb import chat_summary as _akb_summary
        line = _akb_summary("futures")
        if line:
            ctx["asset_kb"] = line
    except Exception:
        pass

    try:  # vol-targeting evidence (#55) — what sizing layer is active and why
        import json as _json
        _vse = PROJECT_ROOT / "data" / "vol_scaling_evidence.json"
        if _vse.exists():
            _ev = _json.loads(_vse.read_text())
            ctx["vol_scaling"] = _ev.get("portfolio", {}).get("verdict")
    except Exception:
        pass

    try:  # signal-meta win-prob model (#56) — informational only, never trades
        import json as _json
        _smp = PROJECT_ROOT / "data" / "signal_meta" / "meta.json"
        if _smp.exists():
            _sm = _json.loads(_smp.read_text()).get("metrics", {})
            ctx["signal_meta"] = (
                "win-prob meta-model: test AUC %s, Brier skill %s -- %s "
                "(informational only, never sizes or blocks trades)"
                % (_sm.get("auc_test"), _sm.get("brier_skill"),
                   "USEFUL" if _sm.get("useful") else "NOT useful yet")
            )
    except Exception:
        pass

    try:  # TTM vol-forecast sidecar (#57) — informational only, never trades
        import json as _json
        _tvf = PROJECT_ROOT / "data" / "ttm_vol_forecast.json"
        if _tvf.exists():
            _tv = _json.loads(_tvf.read_text())
            _bits = []
            for _inst, _t in (_tv.get("today") or {}).items():
                _fc = _t.get("next_day_forecast", {})
                _bits.append("%s rv %s -> ttm %s / garch %s / har %s"
                             % (_inst, _t.get("current_rv"), _fc.get("ttm"),
                                _fc.get("garch"), _fc.get("har")))
            if _bits:
                ctx["vol_forecast"] = (
                    "next-day vol forecasts (annualized %%): " + "; ".join(_bits)
                    + ". " + (_tv.get("backtest_verdict") or "")
                    + " Informational only — never trades.")
    except Exception:
        pass

    try:  # Kronos graded experiment (#58) — verdict on record either way
        import json as _json
        _kre = PROJECT_ROOT / "data" / "kronos_evidence.json"
        if _kre.exists():
            ctx["kronos_experiment"] = _json.loads(_kre.read_text()).get("verdict")
    except Exception:
        pass

    # validated edge (OOS backtest) — promising, NOT a forward result
    ctx["validated_edge"] = (
        "ORB/NQ — validated in clean OUT-OF-SAMPLE walk-forward (6/6 windows, "
        "PF 1.86, OOS net ~$39,973, ~$10k/yr/contract, PAPER). This is a BACKTEST "
        "result only: it says the edge MIGHT work, it does NOT prove it works "
        "forward. Never present this PF as live or as a forward outcome."
    )

    try:  # forward paper ledger (#12) — the REAL test of the validated edge
        import sqlite3 as _sql
        from collections import defaultdict as _ddict
        _db = PROJECT_ROOT / "data" / "paper_ledger.db"
        if _db.exists():
            _con = _sql.connect(str(_db))
            _con.row_factory = _sql.Row
            _rows = [dict(r) for r in _con.execute("select * from paper_trades")]
            _con.close()
            _agg = _ddict(lambda: {"n": 0, "net": 0.0, "wins": 0, "days": 0,
                                   "no_trade": 0, "skipped_event": 0,
                                   "first": None, "last": None})
            for _r in _rows:
                _a = _agg[_r["strategy"]]
                _a["days"] += 1
                _st = _r.get("status")
                if _st == "no_trade":
                    _a["no_trade"] += 1
                elif _st == "skipped_event":
                    _a["skipped_event"] += 1
                _d = _r["date"]
                if _a["first"] is None or _d < _a["first"]:
                    _a["first"] = _d
                if _a["last"] is None or _d > _a["last"]:
                    _a["last"] = _d
                if _r.get("pnl") is not None:
                    _a["n"] += 1
                    _a["net"] += _r["pnl"]
                    if _r["pnl"] > 0:
                        _a["wins"] += 1
            _bits, _total = [], 0
            for _s, _a in sorted(_agg.items()):
                _total += _a["n"]
                _wr = (_a["wins"] / _a["n"] * 100) if _a["n"] else 0
                _bits.append(
                    "%s: %d forward trades, net $%.0f, WR %.0f%% over %d logged days "
                    "(%s→%s; %d no-signal, %d event-skipped)"
                    % (_s, _a["n"], _a["net"], _wr, _a["days"], _a["first"],
                       _a["last"], _a["no_trade"], _a["skipped_event"]))
            if _bits:
                ctx["forward_paper"] = " | ".join(_bits)
                ctx["forward_paper_instructions"] = (
                    "forward_paper is the LIVE forward paper-trade ledger — the real "
                    "test of the validated edge, accruing daily (PAPER/analysis only, "
                    "never live). THIS is the number that matters: validated_edge is "
                    "only an OOS backtest. Right now the forward sample is TINY (%d "
                    "real trades total) — far below the ~20-25-per-edge go-live bar — "
                    "and net is mixed/negative, so say plainly that NOTHING is "
                    "forward-proven yet; most days are no-signal or event-skipped. "
                    "Never pass the backtest PF off as a forward result." % _total)
    except Exception:
        pass

    return ctx


from dashboard.assetdb import router as _assetdb_router
app.include_router(_assetdb_router)


@app.get("/api/signal-meta")
async def signal_meta_model():
    """LightGBM signal-win probability meta-model (#56). Informational only —
    it never sizes, blocks, or places trades."""
    import json as _json
    p = PROJECT_ROOT / "data" / "signal_meta" / "meta.json"
    if not p.exists():
        return {"note": "not trained yet — run scripts/train_signal_meta.py"}
    return _json.loads(p.read_text())


@app.get("/api/kronos")
async def kronos_experiment():
    """Kronos-small graded experiment evidence (#58). Informational only —
    a pre-declared kill gate; nothing here places trades."""
    import json as _json
    p = PROJECT_ROOT / "data" / "kronos_evidence.json"
    if not p.exists():
        return {"note": "not run yet — ~/ttm/kronos_exp.py"}
    return _json.loads(p.read_text())


@app.get("/api/ttm-vol")
async def ttm_vol_forecast():
    """TTM/GARCH/HAR next-day vol forecasts + walk-forward evidence (#57).
    Informational only — never sizes, blocks, or places trades."""
    import json as _json
    out = {}
    for key, fn in (("live", "ttm_vol_forecast.json"), ("evidence", "ttm_vol_evidence.json")):
        p = PROJECT_ROOT / "data" / fn
        if p.exists():
            d = _json.loads(p.read_text())
            d.pop("history", None)  # full history is large; keep the API light
            out[key] = d
    return out or {"note": "not built yet — run ~/ttm/vol_forecast.py --backtest"}


@app.get("/api/vol-scaling")
async def vol_scaling_evidence():
    """A/B backtest evidence for continuous realized-vol exposure scaling (#55)."""
    import json as _json
    p = PROJECT_ROOT / "data" / "vol_scaling_evidence.json"
    if not p.exists():
        return {"note": "not built yet — run scripts/backtest_vol_scaling.py"}
    return _json.loads(p.read_text())


@app.get("/api/macro/summary")
def get_macro_summary_ep():
    """Rates regime + FOMC/CPI calendar (FRED keyless, cached)."""
    from dashboard.macro import get_macro_summary
    return JSONResponse(content=get_macro_summary())


@app.get("/api/macro/day/{date}")
def get_macro_day_ep(date: str):
    """FOMC/CPI tags for one YYYY-MM-DD."""
    from dashboard.macro import day_tags
    return JSONResponse(content=day_tags(date))


@app.get("/api/mirofish")
def get_mirofish(force: bool = False):
    """MiroFish v2 LLM scenario simulation (local Ollama, calibrated, cached)."""
    from dashboard import mirofish as mirofish_mod
    return mirofish_mod.build(force=force)


@app.get("/api/sentiment")
def get_news_sentiment():
    """FinBERT sentiment over the tracked-news feed (per headline + per topic)."""
    from dashboard import sentiment as sentiment_mod
    return JSONResponse(content=sentiment_mod.build())


@app.get("/api/trust")
def get_trust(record: bool = False):
    """Trust ledger — rolling hit-rates of the soft signal layers
    (FinBERT mood vs next-day ES, event-day vol vs trailing median)."""
    from dashboard import trust as trust_mod
    return JSONResponse(content=trust_mod.build(record=record))


@app.get("/api/news")
def get_dashboard_news(limit: int = 40):
    """Free news for tracked topics + macro (Alpaca news + Google RSS, cached)."""
    from dashboard.news_service import get_news
    return JSONResponse(content=get_news(limit))


@app.get("/api/news/topics")
def get_news_topics():
    from dashboard.news_service import list_topics
    return JSONResponse(content={"topics": list_topics()})


@app.post("/api/news/track")
async def track_news_topic(request: Request):
    """Track a new topic (e.g. Tesla, Apple). The hook the chat/ABL calls."""
    from dashboard.news_service import add_topic
    try:
        body = await request.json()
    except Exception:
        body = {}
    label = (body or {}).get("topic") or (body or {}).get("label")
    if not label:
        raise HTTPException(status_code=400, detail="provide 'topic'")
    return JSONResponse(content={"tracked": add_topic(label, ticker=(body or {}).get("ticker"))})


@app.post("/api/news/untrack")
async def untrack_news_topic(request: Request):
    from dashboard.news_service import remove_topic
    try:
        body = await request.json()
    except Exception:
        body = {}
    label = (body or {}).get("topic") or (body or {}).get("label")
    if not label:
        raise HTTPException(status_code=400, detail="provide 'topic'")
    return JSONResponse(content={"tracked": remove_topic(label)})


_NOCACHE = {"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}


@app.get("/legacy")
async def legacy_root():
    """The original vanilla-JS dashboard, kept reachable during the rebuild."""
    return FileResponse(str(STATIC_DIR / "index.html"), headers=_NOCACHE)


@app.get("/{full_path:path}")
async def spa_fallback(full_path: str, request: Request):
    """Serve the React shell for client-side routes (/signals, /trades, ...).

    Does not shadow API/assets/static/openapi/legacy (handled by earlier routes
    and mounts). Unknown paths return the shell so deep links + refresh work.
    #16 clarity variations apply here too (the SPA redirects / -> /live, so the
    ?ui=a|b|off switch + sticky cookie must work on every client route).
    """
    if full_path.startswith(("api/", "assets/", "static/", "spacebg/", "openapi", "legacy", "docs", "redoc")):
        raise HTTPException(status_code=404, detail="Not found")
    target = WEB_DIR / "index.html"
    if not target.exists():
        target = STATIC_DIR / "index.html"
    ui = request.query_params.get("ui")
    if ui is None:
        ui = request.cookies.get("abl_ui")
    return spacebg_inject.render(target, headers=_NOCACHE, ui=ui)


# ── Agent-readable operation IDs (dashboard revamp P1) ───────────────────
# Use route function names as OpenAPI operationIds so the generated TypeScript
# client (and any future agent introspecting /openapi.json) gets clean method
# names like `getDrawdown` instead of `getDrawdownApiDrawdownGet`.
from fastapi.routing import APIRoute as _APIRoute


def _use_route_names_as_operation_ids() -> None:
    seen: set[str] = set()
    for route in app.routes:
        if isinstance(route, _APIRoute):
            name = route.name
            if name in seen:
                suffix = route.path.strip("/").replace("/", "_").replace("{", "").replace("}", "")
                name = f"{name}_{suffix}"
            seen.add(name)
            route.operation_id = name


_use_route_names_as_operation_ids()
