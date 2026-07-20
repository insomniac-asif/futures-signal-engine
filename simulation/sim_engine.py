"""SimEngine — the brain of the simulation system.

Manages all 16 sims, orchestrates entry/exit decisions, enforces global
guards, and logs everything to the analytics database.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from zoneinfo import ZoneInfo

from core.analytics_db import AnalyticsDB
from core.data_service import get_latest_price
from core.market_clock import active_instruments, is_session_active
from core.runtime_state import RUNTIME
from simulation.sim_portfolio import SimPortfolio, now_et_iso
from simulation.sim_signals import SIM_TO_DETECTOR, scan_for_signals
from src.signals.models import Signal

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")

# ── Priority-0 underwater exit timeout (minutes) ──────────────────────
# Force-exit a still-underwater, pre-TP1 trade after this many minutes.
# 0 (or any value <= 0) DISABLES the cut entirely. A walk-forward TIMEOUT
# SWEEP (2026-06-16, clean NQ, ORB + OR_FAILURE) proved EVERY timeout from
# 15→90 min is worse than OFF — the cut systematically knifes trades that
# would recover (ORB OFF $39,973 vs 15m $24,919; OR_FAILURE OFF $27,583 vs
# 15m $2,025). So it ships OFF. Raise this constant to re-enable/tune.
UNDERWATER_EXIT_MIN: float = 0.0

# Bounded slippage on a stop fill: when price gaps THROUGH a stop, a resting stop
# realistically fills a little past it — but only a little. Cap the slip at this
# fraction of the stop price so a fast gap can't be priced at the far bar low (the
# bug that turned a -$400 stop into a -$1,173 drawdown-breach on MGC, 2026-07-13).
STOP_SLIPPAGE_FRAC: float = 0.0003   # 3 bps of price, e.g. ~1.2 pts on gold @ 4100


def _stop_fill_price(signal_stop: float, current_price: float, direction: str) -> float:
    """Realistic bounded fill for a breached stop: at the stop, worsened by the
    SMALLER of (how far price gapped past it) and (STOP_SLIPPAGE_FRAC cap). Never
    the full gapped price."""
    slip = min(abs(signal_stop - current_price), abs(signal_stop) * STOP_SLIPPAGE_FRAC)
    return signal_stop - slip if direction == "LONG" else signal_stop + slip


def _extract_level_from_notes(notes: str) -> str:
    """Extract level type from signal notes for dual opinion context."""
    if not notes:
        return "unknown"
    n = notes.lower()
    for lt in ["onl", "onh", "or_high", "or_low", "pdh", "pdc"]:
        if lt in n:
            return lt
    return "unknown"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_CONFIG_PATH = PROJECT_ROOT / "simulation" / "sim_config.yaml"


class SimEngine:
    """Orchestrates all sims — entries, exits, global guards, persistence."""

    def __init__(self) -> None:
        # Load config
        with open(SIM_CONFIG_PATH) as f:
            self._raw_cfg: dict[str, Any] = yaml.safe_load(f)

        self._global: dict[str, Any] = self._raw_cfg.get("_global", {})
        self._instruments: dict[str, dict[str, Any]] = self._raw_cfg.get("instruments", {})
        self._sim_defs: dict[str, dict[str, Any]] = self._raw_cfg.get("sims", {})

        # Initialize analytics DB
        self.db = AnalyticsDB()

        # Load or create all sim portfolios
        self.sims: dict[str, SimPortfolio] = self.load_all_sims()

        # Signal dedup: per sim, track timestamp keyed by "INSTRUMENT:SETUP:DIRECTION".
        # A dict-of-dicts so the wildcard SIM_EVAL can cool each (inst, setup, dir)
        # independently instead of colliding on a single "last signal" slot.
        self._last_signal: dict[str, dict[str, float]] = {}
        self._signal_cooldown: int = self._global.get("signal_cooldown_seconds", 900)  # 15 min default

        # Reverse map: detector symbol → sim micro symbol, for wildcard sims.
        self._det_to_micro: dict[str, str] = {"ES": "MES", "NQ": "MNQ", "GC": "MGC"}

        # Ex-ante event-filter skip dates (FOMC/CPI/NFP day + day-before), loaded
        # once from events.db. Used only by sims with event_filter: true. Cached
        # for the process; a manual restart refreshes it. No lookahead — these are
        # calendar dates known in advance, never realized outcomes.
        self._event_skip_dates: set = self._load_event_skip_dates()

        # Cache latest signals so dashboard can read them
        self.last_signals_by_inst: dict[str, list] = {}

        # AI call tracking — never double-call for the same signal/trade
        self._ai_called_signals: set[str] = set()  # signal keys that already got AI
        self._ai_called_trades: set[str] = set()   # trade IDs that already got AI
        self.last_ai_explanations: dict[str, str] = {}  # instrument -> last AI text

        logger.info("SimEngine initialized with %d sims", len(self.sims))

    # ── Event filter ───────────────────────────────────────────────

    def _load_event_skip_dates(self) -> set:
        """Load ex-ante FOMC/CPI/NFP skip dates (event day + day-before).

        Returns a set of datetime.date. Dates are calendar dates known in
        advance — no lookahead on realized outcomes. Failures degrade to an
        empty set (event_filter then becomes a no-op, never a crash).
        """
        from datetime import timedelta
        import sqlite3
        skip: set = set()
        try:
            db_path = Path(__file__).resolve().parent.parent / "data" / "events.db"
            conn = sqlite3.connect(str(db_path))
            for (d, t) in conn.execute("select date, event_type from events"):
                if t not in ("FOMC", "CPI", "NFP"):
                    continue
                try:
                    dt = datetime.fromisoformat(str(d)[:10]).date()
                except Exception:
                    continue
                skip.add(dt)
                skip.add(dt - timedelta(days=1))
            conn.close()
        except Exception as e:  # pragma: no cover
            logger.warning("event_filter: could not load events.db (%s); filter disabled", e)
        return skip

    def _is_event_skip_day(self) -> bool:
        """True if today (Eastern) is an ex-ante FOMC/CPI/NFP skip day."""
        if not self._event_skip_dates:
            return False
        today_et = datetime.now(ZoneInfo("America/New_York")).date()
        return today_et in self._event_skip_dates

    # ── Sim loading ────────────────────────────────────────────────

    def load_all_sims(self) -> dict[str, SimPortfolio]:
        """Load or create all sim portfolios defined in config."""
        sims: dict[str, SimPortfolio] = {}
        for sim_id, profile in self._sim_defs.items():
            if not profile.get("enabled", True):
                logger.info("Skipping disabled sim: %s (%s) — %s",
                            sim_id, profile.get("name", ""), profile.get("disable_reason", ""))
                continue
            sim = SimPortfolio(sim_id, profile, self._global)
            loaded = sim.load()
            if not loaded:
                sim.save()
                logger.info("Created new sim: %s (%s)", sim_id, profile.get("name", ""))
            else:
                logger.info(
                    "Loaded sim: %s  bal=$%.2f  trades=%d  dead=%s",
                    sim_id, sim.balance, sim.total_trades, sim.is_dead,
                )
            sims[sim_id] = sim
        return sims

    # ── Global guards ──────────────────────────────────────────────

    def _count_global_open(self) -> int:
        """Total open trades across all sims."""
        return sum(len(s.open_trades) for s in self.sims.values())

    def _count_directional(self, direction: str) -> int:
        """Count sims with open trades in the given direction."""
        count = 0
        for sim in self.sims.values():
            for trade in sim.open_trades:
                if trade.get("direction") == direction:
                    count += 1
                    break  # one per sim is enough to count
        return count

    def _count_global_open_contracts(self) -> int:
        """Total open CONTRACTS (summed qty) across all sims — for the LucidFlex cap."""
        return sum(int(t.get("qty", 1)) for s in self.sims.values() for t in s.open_trades)

    def _open_stop_risk(self) -> float:
        """Summed $ stop-risk across all open trades (stop_pts * point_value * qty)."""
        tot = 0.0
        for s in self.sims.values():
            for t in s.open_trades:
                ep = t.get("entry_price", 0)
                sp = t.get("stop_price", 0)
                tot += abs(ep - sp) * t.get("point_value", 5.0) * t.get("qty", 1)
        return tot

    def _daily_realized_plus_unrealized(self) -> tuple[float, float]:
        """(realized, unrealized) $ P&L for TODAY (ET) across all sims. Unrealized
        marks every OPEN trade to the live price. Used by the daily-loss halt so
        open losers count against the $500 ceiling. list() snapshots avoid mutation
        races with the exit loop."""
        from zoneinfo import ZoneInfo
        today = datetime.now(ZoneInfo("US/Eastern")).strftime("%Y-%m-%d")
        realized = 0.0
        for s in self.sims.values():
            for t in list(s.trade_log):
                if t.get("exit_time", "").startswith(today):
                    realized += t.get("realized_pnl_dollars", 0) or 0
        unreal = 0.0
        for s in self.sims.values():
            for ot in list(s.open_trades):
                inst = ot.get("instrument", "")
                price = get_latest_price(inst) if inst else None
                if not price:
                    continue
                d = ot.get("direction", "")
                delta = (price - ot.get("entry_price", 0)) if d == "LONG" else (ot.get("entry_price", 0) - price)
                unreal += delta * ot.get("qty", 1) * ot.get("point_value", 5.0)
        return realized, unreal

    # Correlated pairs — same-direction trades on these are redundant risk
    _CORRELATED_PAIRS: dict[str, set[str]] = {
        "ES": {"NQ"}, "NQ": {"ES"},
        "MES": {"MNQ", "NQ", "ES"}, "MNQ": {"MES", "ES", "NQ"},
    }

    def _global_can_enter(self, direction: str, instrument: str = "") -> tuple[bool, str]:
        """Check global entry guards (2026-07-06 multi-trade update).

        Enforces:
        1.  Max N concurrent trades (max_global_open_trades, now 3)
        1b. Max TOTAL open contracts across positions (LucidFlex max_contracts=10)
        1c. Max TOTAL open stop-risk ($) across positions (bad-day brake)
        2.  Lunch hour kill switch (11:00-13:00 ET hard block)
        3.  Correlation gating — mode: same_direction | any | off
        4.  Max directional
        5.  Daily loss HALT on REALIZED+UNREALIZED P&L (soft: blocks new entries)
        6.  Max trades per day (0/None = unlimited)
        """
        from datetime import time as dtime
        from core.market_clock import now_et

        # ── Guard 1: Max concurrent trades ───────────────────────
        max_global = self._global.get("max_global_open_trades", 1)
        if self._count_global_open() >= max_global:
            return False, f"max_concurrent_trades ({self._count_global_open()}/{max_global})"

        # ── Guard 1b: Max TOTAL open contracts (LucidFlex max_contracts) ──
        _max_total_ct = self._global.get("max_total_open_contracts", 10)
        _open_ct = self._count_global_open_contracts()
        if _max_total_ct and _open_ct >= _max_total_ct:
            return False, f"max_total_open_contracts ({_open_ct}/{_max_total_ct})"

        # ── Guard 1c: Max TOTAL open stop-risk ($) ───────────────
        _max_total_risk = self._global.get("max_total_open_risk", 0)
        if _max_total_risk:
            _open_risk = self._open_stop_risk()
            if _open_risk >= _max_total_risk:
                return False, f"max_total_open_risk (${_open_risk:.0f} >= ${_max_total_risk:.0f})"

        # ── Guard 1d: One open trade per detector-instrument ─────
        # "different trades simultaneously" = up to N DIFFERENT instruments, not the
        # same instrument stacked. Flip one_trade_per_instrument:false to allow stacking.
        _det_inst = SIM_TO_DETECTOR.get(instrument, instrument) if instrument else ""
        if self._global.get("one_trade_per_instrument", True) and _det_inst:
            for _s in self.sims.values():
                for _t in _s.open_trades:
                    if SIM_TO_DETECTOR.get(_t.get("instrument", ""), _t.get("instrument", "")) == _det_inst:
                        return False, f"instrument_already_open ({_det_inst})"

        # ── Guard 2: Lunch hour kill switch (11:00-13:00 ET) ─────
        now_time = now_et().time()
        if dtime(11, 0) <= now_time < dtime(13, 0):
            return False, "lunch_hour_blocked (11:00-13:00)"

        # ── Guard 3: Correlation gating (mode-gated) ─────────────
        # same_direction: block only same-way legs on correlated instruments
        #                 (ES-long+NQ-long = doubled index beta). Allows GC+index
        #                 and ES/NQ spreads.
        # any: block ANY correlated open (old behaviour). off: no block.
        _corr_mode = self._global.get("correlation_block_mode", "same_direction")
        det_inst = SIM_TO_DETECTOR.get(instrument, instrument) if instrument else ""
        if _corr_mode != "off" and det_inst:
            correlated = self._CORRELATED_PAIRS.get(det_inst, set())
            for sim in self.sims.values():
                for trade in sim.open_trades:
                    trade_inst = SIM_TO_DETECTOR.get(trade.get("instrument", ""), trade.get("instrument", ""))
                    if trade_inst in correlated:
                        trade_dir = trade.get("direction", "")
                        if _corr_mode == "any" or trade_dir == direction:
                            return False, (f"correlation_block ({det_inst} {direction} blocked — "
                                           f"{trade_inst} {trade_dir} open, mode={_corr_mode})")

        # ── Guard 4: Max directional ────────────────────────────
        max_dir = self._global.get("max_directional_sims", 4)
        if self._count_directional(direction) >= max_dir:
            return False, f"max_directional_sims ({direction})"

        # ── Guard 5: Daily loss HALT (REALIZED + UNREALIZED) ─────
        # Soft stop: blocks NEW entries once today's realized+unrealized P&L
        # reaches -daily_loss_halt; existing open trades run to their own stops
        # (the $2000 EOD-trailing flatten remains the hard stop). A 70%-of-halt
        # throttle on realized-only trips a touch earlier.
        _realized, _unreal = self._daily_realized_plus_unrealized()
        _halt = self._global.get("daily_loss_halt", 500.0)
        if (_realized + _unreal) <= -_halt:
            return False, (f"daily_loss_halt (realized+unrealized ${_realized + _unreal:.0f} "
                           f"<= -${_halt:.0f}; open trades run to stops)")
        if _realized < -(_halt * 0.70):
            return False, f"daily_loss_throttle (realized ${_realized:.0f} > 70% of ${_halt:.0f})"

        # ── Guard 6: Max trades per day (0/None = unlimited) ─────
        from zoneinfo import ZoneInfo
        _today_str = datetime.now(ZoneInfo("US/Eastern")).strftime("%Y-%m-%d")
        _trades_today = 0
        for _sim in self.sims.values():
            for _t in _sim.trade_log:
                if _t.get("exit_time", "").startswith(_today_str):
                    _trades_today += 1
            _trades_today += len(_sim.open_trades)
        _max_per_day = self._global.get("max_trades_per_day", 0)
        if _max_per_day and _trades_today >= _max_per_day:
            return False, f"max_trades_per_day ({_trades_today}/{_max_per_day})"

        return True, "ok"

    def get_entry_block_reason(self) -> str | None:
        """Return a human-readable reason entries are globally blocked, or None.
        Mirrors _global_can_enter (2026-07-06) so the dashboard banner == engine."""
        _realized, _unreal = self._daily_realized_plus_unrealized()
        _halt = self._global.get("daily_loss_halt", 500.0)
        if (_realized + _unreal) <= -_halt:
            return (f"Daily loss halt: realized+unrealized ${_realized + _unreal:.0f} "
                    f"reached -${_halt:.0f} (open trades run to stops)")
        if _realized < -(_halt * 0.70):
            return f"Daily loss throttle: realized ${_realized:.0f} exceeds 70% of ${_halt:.0f}"
        _today_str = datetime.now(ET).strftime("%Y-%m-%d")
        _trades_today = 0
        for _sim in self.sims.values():
            for _t in _sim.trade_log:
                if _t.get("exit_time", "").startswith(_today_str):
                    _trades_today += 1
            _trades_today += len(_sim.open_trades)
        _max_per_day = self._global.get("max_trades_per_day", 0)
        if _max_per_day and _trades_today >= _max_per_day:
            return f"Daily trade limit reached ({_trades_today}/{_max_per_day})"
        _max_total_ct = self._global.get("max_total_open_contracts", 10)
        if _max_total_ct and self._count_global_open_contracts() >= _max_total_ct:
            return f"Max total open contracts ({self._count_global_open_contracts()}/{_max_total_ct})"
        if not RUNTIME.can_enter:
            return "Runtime state: entries disabled"
        for sim in self.sims.values():
            ok, reason = sim.can_trade()
            if not ok:
                return reason.replace("_", " ").title()
        return None

    # ── Entry logic ────────────────────────────────────────────────

    def check_entries(self) -> int:
        """Scan for signals and attempt entries across all eligible sims.

        Only scans instruments whose trading sessions are currently active,
        respecting each instrument's own session window.

        Returns:
            Number of new trades opened.
        """
        if not RUNTIME.can_enter:
            return 0

        # Drawdown gate — Lucid EOD TRAILING model: the floor trails UP on each
        # end-of-day high and never down; an intraday drop below it is a breach.
        # On breach: close all positions, log the blow, and continue (reset-and-
        # continue, Asif's choice). The BREACH DECISION is the EOD-trailing tracker
        # rebuilt from realized history via the shared helper (identical to the
        # dashboard's /api/drawdown). DrawdownManager is kept ONLY for the blow-event
        # log + Discord alert — not for the breach decision (it was the old daily
        # $2k loss-limit model that read $0 with no trades today).
        try:
            from src.risk.drawdown_manager import DrawdownManager
            from src.risk.drawdown import trailing_tracker_from_eod, apply_blow_rebaseline
            dd = DrawdownManager()
            today_str = datetime.now(ET).strftime("%Y-%m-%d")
            daily_pnl = 0.0
            by_day: dict[str, float] = {}
            start_total = 0.0
            for sim in self.sims.values():
                start_total += getattr(sim, "balance_start", 50000)
                for t in sim.trade_log:
                    et_ = t.get("exit_time", "")
                    pnl_ = t.get("realized_pnl_dollars", 0)
                    if et_.startswith(today_str):
                        daily_pnl += pnl_
                    d_ = et_[:10]
                    if d_:
                        by_day[d_] = by_day.get(d_, 0.0) + pnl_
            if start_total <= 0:
                start_total = 50000.0
            # POST-BLOW RE-BASELINE (Asif 2026-07-03): after a blow the trail restarts
            # from baseline; pre-blow history lives in the post-mortem. Keep the FULL
            # history around for the post-mortem record below.
            full_by_day = dict(by_day)
            by_day, start_total, _blow_d = apply_blow_rebaseline(by_day, start_total)
            dd.set_realized(daily_pnl)
            positions: dict[str, dict] = {}
            for sim in self.sims.values():
                for ot in sim.open_trades:
                    inst = ot.get("instrument", "")
                    price = get_latest_price(inst)
                    if price and inst:
                        entry_p = ot.get("entry_price", 0)
                        direction = ot.get("direction", "")
                        qty = ot.get("qty", 1)
                        pv = ot.get("point_value", 5.0)
                        upnl = ((price - entry_p) if direction == "LONG" else (entry_p - price)) * qty * pv
                        existing = positions.get(inst, {"upnl": 0})
                        existing["upnl"] = existing.get("upnl", 0) + upnl
                        positions[inst] = existing
            dd.update_positions(positions)

            # EOD-trailing breach: live equity = EPOCH realized + open upnl, vs the
            # floor rebuilt from completed-day EOD highs (today excluded so it can
            # breach but not yet raise the floor). Epoch-based (not sim balances):
            # sims keep cumulative balances across blows, but the ACCOUNT model
            # re-baselines — identical value when no blow has occurred.
            cur_equity = (start_total + sum(by_day.values())
                          + sum(p.get("upnl", 0) for p in positions.values()))
            _tracker = trailing_tracker_from_eod(by_day, start_total, 2000.0,
                                                 before_date=today_str)
            try:
                _tracker.save_to_db()  # durable EOD-trailing record -> data/risk_state.db
            except Exception:
                logger.debug("drawdown save_to_db failed", exc_info=True)
            _dd_state = _tracker.check_intraday(cur_equity)

            if _dd_state.status.value == "BREACHED":
                logger.warning(
                    "EOD-TRAILING BREACH — equity $%.0f <= floor $%.0f (HWM $%.0f); "
                    "closing all positions and resetting",
                    cur_equity, _tracker.drawdown_floor, _tracker.high_water_mark)
                # POST-MORTEM (Asif 2026-07-03: "record the post mortem, where I can go
                # back and view the history and more") — capture the FULL story of the
                # epoch that blew BEFORE the trail re-baselines and forgets it.
                _pm = {
                    "blow_timestamp": datetime.now(ET).isoformat(),
                    "trigger": "trailing_drawdown",
                    "equity_at_breach": round(cur_equity, 2),
                    "high_water_mark": round(_tracker.high_water_mark, 2),
                    "drawdown_floor": round(_tracker.drawdown_floor, 2),
                    "max_drawdown": 2000.0,
                    "epoch_start_equity": round(start_total, 2),
                    "epoch_realized_pnl": round(sum(by_day.values()), 2),
                    "previous_blow_date": _blow_d,
                    "daily_pnl_epoch": {d: round(v, 2) for d, v in sorted(by_day.items())},
                    "daily_pnl_full_history": {d: round(v, 2) for d, v in sorted(full_by_day.items())},
                    "open_positions_at_breach": {
                        k: {kk: round(vv, 2) if isinstance(vv, float) else vv
                            for kk, vv in v.items()} for k, v in positions.items()},
                    "forced_closes": [],
                    "note": ("account re-baselines to $%.0f after this blow (Asif's rule); "
                             "this record preserves the epoch that blew" % start_total),
                }
                # Close all open trades across all sims (recording each forced close)
                for sim_id, sim in self.sims.items():
                    for trade in list(sim.open_trades):
                        price = get_latest_price(trade["instrument"])
                        if price is None:
                            price = trade["entry_price"]
                        closed = sim.record_close(trade["trade_id"], price, "account_blow")
                        if closed:
                            self._log_trade_close(sim_id, closed)
                            try:
                                _pm["forced_closes"].append({
                                    "sim": sim_id,
                                    "instrument": closed.get("instrument"),
                                    "direction": closed.get("direction"),
                                    "entry_price": closed.get("entry_price"),
                                    "exit_price": closed.get("exit_price", price),
                                    "realized_pnl_dollars": closed.get("realized_pnl_dollars"),
                                })
                            except Exception:
                                pass
                # Log the blow event (account_blows DB) + reset the daily counter
                blow_event = dd.trigger_blow("trailing_drawdown")
                _pm["blow_id"] = blow_event.blow_id
                _pm["blow_count"] = dd._blow_count
                # durable, atomic post-mortem file (data/postmortems/blow_<ts>.json)
                try:
                    import json as _pj
                    _pm_dir = PROJECT_ROOT / "data" / "postmortems"
                    _pm_dir.mkdir(parents=True, exist_ok=True)
                    _pm_name = "blow_%s.json" % datetime.now(ET).strftime("%Y%m%d_%H%M%S")
                    _tmp = _pm_dir / (_pm_name + ".tmp")
                    _tmp.write_text(_pj.dumps(_pm, indent=2, default=str))
                    _tmp.replace(_pm_dir / _pm_name)
                    logger.critical("post-mortem written: data/postmortems/%s", _pm_name)
                except Exception:
                    logger.exception("post-mortem write failed (blow still logged to DB)")
                # Discord blow alert
                try:
                    from src.ai.discord import send_blow_alert
                    send_blow_alert(
                        blow_count=dd._blow_count,
                        pnl_at_blow=blow_event.total_pnl_at_blow,
                        open_positions=sum(len(s.open_trades) for s in self.sims.values()),
                    )
                except Exception:
                    pass
                # Don't return 0 — continue scanning for signals after reset
            elif _dd_state.status.value in ("DANGER", "WARNING"):
                # Near the trailing floor — best-effort Discord warning.
                try:
                    from src.ai.discord import send_drawdown_warning
                    send_drawdown_warning(round(cur_equity - start_total, 2),
                                          round(_dd_state.cushion, 2))
                except Exception:
                    pass
        except Exception:
            logger.debug("Drawdown check in check_entries failed", exc_info=True)

        # Determine which detector-level instruments are in an active session
        all_det_instruments = sorted({
            SIM_TO_DETECTOR.get(sd.get("instrument", ""), sd.get("instrument", ""))
            for sd in self._sim_defs.values()
        })
        live_instruments = active_instruments(all_det_instruments)
        if not live_instruments:
            return 0

        # Scan for signals only on session-active instruments
        try:
            signals_by_inst = scan_for_signals(active_only=live_instruments)
        except Exception:
            logger.exception("Signal scan failed")
            return 0

        # Cache for dashboard instrument status
        self.last_signals_by_inst = signals_by_inst

        if not signals_by_inst:
            return 0

        entries_made = 0

        for sim_id, sim in self.sims.items():
            # Per-sim entry check
            can, reason = sim.can_trade()
            if not can:
                continue

            sim_instrument_cfg = sim.profile.get("instrument", "")
            sim_signal_mode_cfg = sim.profile.get("signal_mode", "")

            # Optional per-(detector-instrument) strategy allowlist. When present,
            # ONLY the listed (instrument, setup) pairs may trade — used to pin the
            # wildcard SIM_EVAL to the WF-validated survivors. Missing/empty = no
            # restriction (legacy behaviour preserved for every other sim).
            allowed_setups: dict = sim.profile.get("allowed_setups") or {}

            # Optional ex-ante event filter: skip the whole sim on FOMC/CPI/NFP
            # day + day-before. No lookahead (calendar dates known in advance).
            if sim.profile.get("event_filter") and self._is_event_skip_day():
                continue

            # Build the candidate list of detector instruments this sim may trade.
            # Wildcard ("ANY"/"*") means iterate over every instrument currently
            # producing signals; otherwise fall back to the one configured instrument.
            wildcard_inst = sim_instrument_cfg in ("ANY", "*", "")
            wildcard_mode = sim_signal_mode_cfg in ("ANY", "*", "")
            if wildcard_inst:
                candidate_dets = [d for d in signals_by_inst.keys() if is_session_active(d)]
            else:
                one_det = SIM_TO_DETECTOR.get(sim_instrument_cfg, sim_instrument_cfg)
                if not is_session_active(one_det):
                    continue
                candidate_dets = [one_det]
            if not candidate_dets:
                continue

            # Pick the highest-conviction signal that (a) passes the sim's
            # strategy filter and (b) is not in cooldown for this specific
            # (instrument, setup, direction) triple. Signals are sorted by
            # conviction so we take the first that clears cooldown.
            matched_signal: Signal | None = None
            det_instrument: str = ""
            sim_instrument: str = ""
            sim_signal_mode: str = ""
            _wildcard_cooldown_hit = False
            for cand_det in candidate_dets:
                inst_signals = signals_by_inst.get(cand_det, [])
                if not inst_signals:
                    continue
                for sig in inst_signals:
                    sig_setup = sig.setup_type.value if hasattr(sig.setup_type, "value") else str(sig.setup_type)
                    if not wildcard_mode and sig_setup != sim_signal_mode_cfg:
                        continue
                    # allowed_setups guard: when configured, the (detector
                    # instrument, setup) pair must be explicitly whitelisted.
                    if allowed_setups and sig_setup not in allowed_setups.get(cand_det, []):
                        continue
                    sig_dir = sig.direction.value if hasattr(sig.direction, "value") else str(sig.direction)
                    _candidate_key = f"{cand_det}:{sig_setup}:{sig_dir}"
                    _sim_cooldowns = self._last_signal.get(sim_id, {})
                    _last_ts = _sim_cooldowns.get(_candidate_key, 0.0)
                    if (time.monotonic() - _last_ts) < self._signal_cooldown:
                        _wildcard_cooldown_hit = True
                        continue
                    matched_signal = sig
                    det_instrument = cand_det
                    sim_signal_mode = sig_setup
                    sim_instrument = (
                        self._det_to_micro.get(cand_det, cand_det)
                        if wildcard_inst else sim_instrument_cfg
                    )
                    break
                if matched_signal is not None:
                    break

            if matched_signal is None:
                if _wildcard_cooldown_hit:
                    # Silently suppressed by cooldown — don't log as blocked
                    pass
                continue

            # Check min conviction — default 0.0 (brain scoring is the quality gate)
            min_conv = sim._cfg("min_conviction", 0.0)
            if min_conv > 0 and matched_signal.conviction_score < min_conv:
                continue

            # Quality gate — secondary safety net (primary is in brain.py)
            from src.signals.quality_gate import gate_signal
            from src.signals.tier_lookup import get_tier
            from src.signals.brain import _extract_level_type_from_notes, _classify_signal_session
            _lt = _extract_level_type_from_notes(matched_signal.notes)
            _ss = _classify_signal_session(matched_signal.timestamp)
            _td = get_tier(sim_signal_mode, _lt, det_instrument, _ss)
            _ok, _reason, _ev = gate_signal(sim_signal_mode, matched_signal.risk_reward, _td)
            if not _ok:
                logger.info("[%s] Quality gate rejected: %s", sim_id, _reason)
                continue

            # Cooldown already checked inline during match (per-key).
            # Compute dedup_key and now_ts here for the post-entry record below.
            direction_val = matched_signal.direction.value if hasattr(matched_signal.direction, "value") else str(matched_signal.direction)
            dedup_key = f"{det_instrument}:{sim_signal_mode}:{direction_val}"
            now_ts = time.monotonic()

            # Global guards
            direction = matched_signal.direction.value if hasattr(matched_signal.direction, "value") else str(matched_signal.direction)
            global_ok, global_reason = self._global_can_enter(direction, sim_instrument)
            if not global_ok:
                self._log_signal(sim_id, sim_instrument, matched_signal, "blocked", global_reason)
                continue

            # Compute position size
            inst_cfg = self._instruments.get(sim_instrument, {})
            point_value = inst_cfg.get("point_value", 5.0)
            commission_rt = inst_cfg.get("commission_rt", 0.62)
            tick_size = inst_cfg.get("tick_size", 0.25)
            slippage_ticks = inst_cfg.get("slippage_ticks", 1)

            # Use live price for entry instead of stale signal price
            live_price = get_latest_price(sim_instrument)
            if live_price is None:
                continue

            # Price sanity check — reject stale signals
            signal_entry = matched_signal.entry_price
            if signal_entry > 0:
                # Reject if signal entry diverges > 0.3% from live price
                price_divergence = abs(live_price - signal_entry) / signal_entry
                if price_divergence > 0.003:
                    logger.info(
                        "[%s] Signal rejected — entry %.2f diverges %.2f%% from live %.2f",
                        sim_id, signal_entry, price_divergence * 100, live_price,
                    )
                    continue
                # Reject if live price has already blown through the stop
                stop = matched_signal.stop_price
                if direction == "LONG" and live_price <= stop:
                    logger.info("[%s] Signal rejected — live price %.2f already at/below stop %.2f", sim_id, live_price, stop)
                    continue
                if direction == "SHORT" and live_price >= stop:
                    logger.info("[%s] Signal rejected — live price %.2f already at/above stop %.2f", sim_id, live_price, stop)
                    continue

            risk_pct = sim._cfg("risk_per_trade_pct", 0.004)  # 0.4% base risk (2026-07-14: was 0.01 — survive 8-loss streak in the $2k trailing DD)

            # 2x S-tier sizing DISABLED in eval (2026-07-14): S-tier has no validated
            # forward edge and 2x was behind 2 of 4 eval liquidations — flat risk in eval.
            _sig_tier = getattr(matched_signal, "brain_tier", "") or ""
            # if _sig_tier == "S":
            #     risk_pct = min(risk_pct * 2.0, 0.02)  # 2x on S-tier, capped at 2%
            risk_dollars = min(sim.balance * risk_pct, 250.0)  # hard cap $250/trade (8-loss survival in $2k DD)
            stop_distance_points = abs(live_price - matched_signal.stop_price)

            if stop_distance_points <= 0:
                self._log_signal(sim_id, sim_instrument, matched_signal, "blocked", "zero_stop_distance")
                continue

            # ── Contract selection: manage MICROS and MINIS (2026-07-06) ──
            # Prefer the MINI (fewer contracts, cheaper commission, and it can reach
            # the risk target within the 10-contract cap where micros would clip)
            # whenever a WHOLE mini fits the budget by FLOOR division (never rounds
            # risk up). Else size in micros. Force micro during a loss-streak so the
            # downstream 50/75% shrink isn't a 1-lot no-op. Cap qty by remaining
            # total-contract headroom so 3 concurrent can't exceed 10.
            _micro_sym = self._det_to_micro.get(det_instrument, det_instrument)
            _mini_sym = det_instrument
            _headroom = self._global.get("max_total_open_contracts", 10) - self._count_global_open_contracts()
            if _headroom < 1:
                self._log_signal(sim_id, sim_instrument, matched_signal, "blocked", "no_contract_headroom")
                continue
            _streak_now = max((s.consecutive_losses for s in self.sims.values()), default=0)

            def _size_for(_sym):
                _cfg = self._instruments.get(_sym, {})
                _pv = _cfg.get("point_value", 5.0)
                _comm = _cfg.get("commission_rt", 0.62)
                _rpc = stop_distance_points * _pv + _comm
                if _rpc <= 0:
                    return None
                _q = min(int(risk_dollars / _rpc), 10, _headroom)  # FLOOR — never rounds risk up
                if _q < 1 or get_latest_price(_sym) is None:
                    return None
                return {"sym": _sym, "pv": _pv, "comm": _comm, "rpc": _rpc, "qty": _q}

            _mini_fit = None if _streak_now >= 2 else _size_for(_mini_sym)
            _micro_fit = _size_for(_micro_sym)
            _choice = _mini_fit or _micro_fit          # prefer mini when a whole one fits
            if _choice is None:
                # Risk budget < 1 micro (near-dead account) or no price — 1 micro if priced.
                if get_latest_price(_micro_sym) is None:
                    self._log_signal(sim_id, sim_instrument, matched_signal, "blocked", "no_live_price")
                    continue
                _mc = self._instruments.get(_micro_sym, {})
                _pv0 = _mc.get("point_value", 5.0)
                _cm0 = _mc.get("commission_rt", 0.62)
                _choice = {"sym": _micro_sym, "pv": _pv0, "comm": _cm0,
                           "rpc": stop_distance_points * _pv0 + _cm0, "qty": 1}
            sim_instrument = _choice["sym"]
            point_value = _choice["pv"]
            commission_rt = _choice["comm"]
            risk_per_contract = _choice["rpc"]
            qty = _choice["qty"]

            # ── Streak-adjusted sizing ────────────────────────────
            # Reduce position size after consecutive losses to protect cushion.
            _streak_count = max(
                (s.consecutive_losses for s in self.sims.values()),
                default=0,
            )
            if _streak_count >= 3:
                qty = max(1, qty // 2)
                logger.info(
                    "[%s] Streak sizing: %d consec losses → 50%% size (qty=%d)",
                    sim_id, _streak_count, qty,
                )
            elif _streak_count >= 2:
                qty = max(1, int(qty * 0.75))
                logger.info(
                    "[%s] Streak sizing: %d consec losses → 75%% size (qty=%d)",
                    sim_id, _streak_count, qty,
                )

            # ── GARCH volatility sizing ─────────────────────────────
            # Reduce size in high-volatility regimes to protect against outsized losses.
            # 0.7x in HIGH_VOL, 0.5x in EXTREME_VOL. Normal/Low = no change.
            try:
                from analysis.garch_model import GARCHModel
                _garch = GARCHModel()
                _inst_data = None
                for _s in self.sims.values():
                    if _s.profile.get("instrument") == sim_instrument:
                        _inst_data = _s.profile.get("_last_data")
                        break
                if _inst_data is not None and hasattr(_inst_data, "close") and len(_inst_data) > 30:
                    _returns = _inst_data["close"].pct_change().dropna().values
                    _vol_regime = _garch.get_vol_regime(_returns)
                    if _vol_regime == "EXTREME":
                        qty = max(1, int(qty * 0.5))
                        logger.info("[%s] GARCH EXTREME vol → 50%% size (qty=%d)", sim_id, qty)
                    elif _vol_regime == "HIGH":
                        qty = max(1, int(qty * 0.7))
                        logger.info("[%s] GARCH HIGH vol → 70%% size (qty=%d)", sim_id, qty)
            except Exception:
                pass  # GARCH unavailable — proceed with unadjusted size

            # ── Continuous realized-vol targeting (#55, JF 2024) ──
            # Upgrade over the bucketed GARCH downscale above: scale exposure
            # by clamp(median vol / current vol, 0.5-1.5) from ~/assetdb.
            # Only active once backtest evidence approved it (trust gate).
            try:
                from src.risk.vol_scaling import live_enabled, live_vol_scalar
                if live_enabled():
                    _vscalar, _vreason = live_vol_scalar(sim_instrument)
                    if abs(_vscalar - 1.0) > 0.01:
                        qty = max(1, min(10, int(round(qty * _vscalar))))
                        logger.info(
                            "[%s] Vol targeting: scalar %.2f (%s) -> qty=%d",
                            sim_id, _vscalar, _vreason, qty,
                        )
            except Exception:
                pass  # sizing must never crash on the vol layer

            # ── Pre-trade cushion check ───────────────────────────
            # Skip if this single trade risks ≥40% of remaining cushion.
            _daily_cap_entry = self._global.get("daily_loss_cap", 500.0)
            _today_str_entry = datetime.now(ET).strftime("%Y-%m-%d")
            _realized_today = sum(
                t.get("realized_pnl_dollars", 0)
                for s in self.sims.values()
                for t in s.trade_log
                if t.get("exit_time", "").startswith(_today_str_entry)
            )
            _cushion = _daily_cap_entry - abs(min(0.0, _realized_today))
            _signal_risk = stop_distance_points * point_value * qty
            if _cushion > 0 and _signal_risk > _cushion * 0.40:
                logger.info(
                    "[%s] cushion_protect: trade risk $%.0f vs cushion $%.0f (>40%%) — blocked",
                    sim_id, _signal_risk, _cushion,
                )
                self._log_signal(sim_id, sim_instrument, matched_signal, "blocked",
                                 f"cushion_protect (risk ${_signal_risk:.0f} vs cushion ${_cushion:.0f})")
                continue

            # Apply slippage to live price
            slippage_points = slippage_ticks * tick_size
            if direction == "LONG":
                entry_price = live_price + slippage_points
            else:
                entry_price = live_price - slippage_points

            # Strip the signal-time "Entry X → Stop Y → Target Z (R:R N)"
            # boilerplate from the raw signal notes. Those numbers were the
            # brain's scan-time prices, not the live execution; keeping them
            # verbatim produces a second conflicting set of numbers on the
            # dashboard. The rationale text around them is preserved.
            raw_notes = matched_signal.notes or ""
            _sanitized_notes = re.sub(
                r"Entry\s+[\d.]+\s*(?:→|->)\s*Stop\s+[\d.]+\s*(?:→|->)\s*Target\s+[\d.]+\s*\(R:R\s+[\d.]+:?\d*\)\.?\s*",
                "",
                raw_notes,
            ).strip()

            # Build trade dict
            trade_id = f"{sim_id}__{uuid.uuid4().hex[:12]}"
            trade: dict[str, Any] = {
                "trade_id": trade_id,
                "sim_id": sim_id,
                "instrument": sim_instrument,
                "direction": direction,
                "entry_price": round(entry_price, 4),
                "qty": qty,
                "signal_mode": sim_signal_mode,
                "point_value": point_value,
                "commission_rt": commission_rt,
                "stop_price": matched_signal.stop_price,
                "target_price": matched_signal.target_price,
                # Recompute TP levels from ACTUAL entry price (not scan-time price)
                # because entry_price is overridden to live_price + slippage above
                "tp1_price": None,
                "tp2_price": None,
                "tp3_price": None,
                "tp1_hit": None,  # timestamp when TP1 hit
                "tp2_hit": None,  # timestamp when TP2 hit
                "breakeven_stop": False,  # True after TP1 hit
                "trailing_active": False,  # True after TP2 hit — trail 1R behind price
                "conviction_score": matched_signal.conviction_score,
                "risk_reward": matched_signal.risk_reward,  # Use signal's scan-time R:R (single source of truth)
                # `risk_dollars` is the ACTUAL dollar risk of the executed trade
                # (stop_distance × point_value × qty), not the pre-cap target from
                # `sim.balance × risk_pct`. qty caps + GARCH/streak trims can bring
                # the real risk well below the 1%/2% target; the dashboard needs the
                # real number to avoid implying a bigger position than was taken.
                "risk_dollars": round(stop_distance_points * point_value * qty, 2),
                "notes": _sanitized_notes,
            }

            # Signal-meta win probability (#56) — INFORMATIONAL ONLY.
            # Logged for grading, dashboard, and ABL chat; it never sizes,
            # blocks, or places trades. That line is hard.
            try:
                from datetime import datetime as _dt
                from zoneinfo import ZoneInfo as _ZI
                from src.signals.meta_win_prob import predict_win_prob
                _now_et = _dt.now(_ZI("America/New_York"))
                _mp = predict_win_prob({
                    "strategy": sim_signal_mode,
                    "instrument": det_instrument,
                    "direction": direction,
                    "session": _ss,
                    "level_type": _lt,
                    "tier": _sig_tier,
                    "signal_score": matched_signal.conviction_score,
                    "hour": _now_et.hour,
                    "dow": _now_et.weekday(),
                    "month": _now_et.month,
                    "stop_dist_pct": (stop_distance_points / entry_price)
                                     if entry_price else None,
                })
                if _mp is not None:
                    trade["meta_p_win"] = _mp["p_win"]
                    trade["meta_useful"] = _mp["useful"]
                    logger.info(
                        "[%s] Signal-meta p_win=%.3f (useful=%s, AUC=%s) — informational only",
                        sim_id, _mp["p_win"], _mp["useful"], _mp["model_auc"],
                    )
            except Exception:
                pass  # the meta layer must never affect trading

            # Recompute TP levels from actual entry price + stop
            actual_entry = trade["entry_price"]
            actual_stop = trade["stop_price"]
            r = abs(actual_entry - actual_stop)
            if r > 0 and direction == "LONG" and actual_stop < actual_entry:
                trade["tp1_price"] = round(actual_entry + r, 4)
                trade["tp2_price"] = round(actual_entry + 1.5 * r, 4)
                tp3_c = actual_entry + 2.0 * r
                trade["tp3_price"] = round(max(trade["target_price"], tp3_c), 4)
            elif r > 0 and direction == "SHORT" and actual_stop > actual_entry:
                trade["tp1_price"] = round(actual_entry - r, 4)
                trade["tp2_price"] = round(actual_entry - 1.5 * r, 4)
                tp3_c = actual_entry - 2.0 * r
                trade["tp3_price"] = round(min(trade["target_price"], tp3_c), 4)

            # Also recompute R:R from actual entry
            if r > 0:
                actual_reward = abs(trade["target_price"] - actual_entry)
                trade["risk_reward"] = round(actual_reward / r, 2)

            # Block if recalculated R:R exceeds brain's MAX (stop too tight at live price)
            if trade["risk_reward"] > 10.0:
                self._log_signal(sim_id, sim_instrument, matched_signal, "blocked",
                                 f"live_rr_too_high_{trade['risk_reward']:.1f}")
                continue

            # Block if live R:R too LOW (2026-07-14): sub-1.5R entries are structurally
            # -EV at a ~28% win rate (need >=2.5:1 payoff). Was unbounded on the low side.
            if trade["risk_reward"] < 1.5:
                self._log_signal(sim_id, sim_instrument, matched_signal, "blocked",
                                 f"live_rr_too_low_{trade['risk_reward']:.2f}")
                continue

            # Record the open trade
            try:
                sim.record_open(trade)
                entries_made += 1
                self._last_signal.setdefault(sim_id, {})[dedup_key] = now_ts
                self._log_signal(sim_id, sim_instrument, matched_signal, "entered", "")
                logger.info(
                    "[%s] ENTRY %s %s @ %.2f x%d (conviction=%.2f, R:R=%.2f)",
                    sim_id, direction, sim_instrument, entry_price, qty,
                    matched_signal.conviction_score, matched_signal.risk_reward,
                )
                # Discord + AI on trade entry
                try:
                    from src.ai.discord import send_signal_alert
                    from src.signals.signal_tier import classify_signal_tier
                    tier_info = classify_signal_tier(matched_signal)
                    if tier_info["tier"] in ("S", "A"):
                        send_signal_alert(
                            instrument=det_instrument, direction=direction,
                            tier=tier_info["tier"],
                            entry_price=entry_price, stop_price=matched_signal.stop_price,
                            target_price=matched_signal.target_price,
                            win_rate=tier_info.get("win_rate", 40),
                            notes=matched_signal.notes[:200],
                            risk_reward=trade.get("risk_reward", 0),
                            brain_score=matched_signal.conviction_score * 20,
                            tp1_price=trade.get("tp1_price") or 0,
                            tp2_price=trade.get("tp2_price") or 0,
                            tp3_price=trade.get("tp3_price") or 0,
                            setup_name=sim_signal_mode,
                            regime=matched_signal.context.get("regime", ""),
                        )
                except Exception:
                    pass
                # AI explain — once per signal, cached
                ai_key = f"{det_instrument}:{sim_signal_mode}:{direction}:{int(now_ts)//600}"
                if ai_key not in self._ai_called_signals:
                    self._ai_called_signals.add(ai_key)
                    try:
                        from src.ai.explainer import explain_signal
                        from src.signals.signal_tier import classify_signal_tier
                        ti = classify_signal_tier(matched_signal)
                        ai_text = explain_signal(
                            instrument=det_instrument, direction=direction,
                            level_type=ti.get("level_type", ""),
                            entry_price=entry_price, stop_price=matched_signal.stop_price,
                            target_price=matched_signal.target_price,
                            tier=ti["tier"], win_rate=ti.get("win_rate", 40),
                            notes=matched_signal.notes[:200],
                        )
                        if ai_text:
                            self.last_ai_explanations[det_instrument] = ai_text
                    except Exception:
                        pass

                    # Dual opinion for Tier S signals only
                    try:
                        brain_tier = ti.get("tier", "") if ti else ""
                    except Exception:
                        brain_tier = ""

                    if brain_tier == "S":
                        try:
                            from src.ai.explainer import dual_opinion
                            sig_session = matched_signal.context.get("session", "")
                            sig_regime = matched_signal.context.get("regime", "")
                            opinions = dual_opinion(
                                instrument=det_instrument,
                                direction=direction,
                                setup=sim_signal_mode,
                                level_type=_extract_level_from_notes(matched_signal.notes),
                                entry_price=live_price,
                                stop_price=matched_signal.stop_price,
                                target_price=matched_signal.target_price,
                                tier="S",
                                win_rate=ti.get("win_rate", 40),
                                session=sig_session,
                                regime=sig_regime,
                                notes=matched_signal.notes,
                            )
                            if opinions.get("claude") or opinions.get("gpt"):
                                self.last_ai_explanations[f"{det_instrument}_dual"] = json.dumps(opinions)
                        except Exception:
                            logger.debug("Dual opinion failed", exc_info=True)
            except Exception:
                logger.exception("[%s] Failed to record open trade", sim_id)

        if entries_made:
            logger.info("check_entries: %d new trades opened", entries_made)
        return entries_made

    # ── Exit logic ─────────────────────────────────────────────────

    def check_exits(self) -> int:
        """Check all open trades for exit conditions.

        Checks uPnL drawdown at the sim level first (liquidate all if
        equity breaches the trailing drawdown floor), then evaluates
        per-trade exit conditions.

        Returns:
            Number of trades closed.
        """
        if not RUNTIME.can_exit:
            return 0

        exits_made = 0

        for sim_id, sim in self.sims.items():
            if not sim.open_trades:
                continue

            # ── Per-trade exit checks FIRST ───────────────────────
            # A resting stop fills at its own stop price (with bounded slippage)
            # BEFORE any account-level liquidation. Previously the Priority-0
            # drawdown breach ran first and force-closed at the gapped MARKET
            # price, blowing a trade's own stop by many points — a fast MGC gap
            # turned a ~-$400 stop into a -$1,173 breach (2026-07-13). Honoring
            # stops first contains each loss near its stop, and often keeps the
            # account from breaching at all.
            for trade in list(sim.open_trades):
                try:
                    if self._check_trade_exit(sim, trade):
                        exits_made += 1
                except Exception:
                    logger.exception(
                        "[%s] Error checking exit for trade %s",
                        sim_id, trade.get("trade_id", "?"),
                    )

            # ── Then Priority 0: uPnL drawdown liquidation ────────
            # If live equity (balance + unrealized P&L) STILL breaches the
            # trailing drawdown floor after stops filled, force-close whatever
            # remains (positions not past their own stops). Mirrors Lucid's uPnL
            # drawdown rule — but now it's the backstop, not the first responder.
            if sim.open_trades and sim.would_breach_drawdown(get_latest_price):
                equity = sim.equity(get_latest_price)
                floor = sim.peak_balance - sim.death_drawdown
                logger.warning(
                    "[%s] DRAWDOWN BREACH — equity $%.2f <= floor $%.2f "
                    "(peak $%.2f - dd $%.2f).  Liquidating %d remaining position(s).",
                    sim_id, equity, floor,
                    sim.peak_balance, sim.death_drawdown,
                    len(sim.open_trades),
                )
                for trade in list(sim.open_trades):
                    price = get_latest_price(trade["instrument"])
                    if price is None:
                        price = trade["entry_price"]  # fallback
                    closed_trade = sim.record_close(
                        trade["trade_id"], price, "drawdown_breach",
                    )
                    if closed_trade:
                        self._log_trade_close(sim_id, closed_trade)
                        exits_made += 1

        if exits_made:
            logger.info("check_exits: %d trades closed", exits_made)
        return exits_made

    def _check_trade_exit(self, sim: SimPortfolio, trade: dict[str, Any]) -> bool:
        """Evaluate exit conditions for a single open trade.

        Returns:
            True if the trade was closed.
        """
        trade_id = trade["trade_id"]
        instrument = trade["instrument"]
        direction = trade["direction"]
        entry_price = trade["entry_price"]
        qty = trade["qty"]
        point_value = trade.get("point_value", 5.0)

        # Microscalping protection: min 30 sec hold (Lucid flags <5 sec)
        from datetime import datetime, timezone
        entry_time = trade.get("entry_time")
        if entry_time:
            try:
                if isinstance(entry_time, str):
                    entry_time = datetime.fromisoformat(entry_time)
                elapsed = (datetime.now(timezone.utc) - entry_time.astimezone(timezone.utc)).total_seconds()
                if elapsed < 30:
                    return False  # Don't check exits until 30 sec hold met
            except Exception:
                pass  # If time parsing fails, don't block exits

        # Fetch current price (use sim instrument name — data_service handles mapping)
        current_price = get_latest_price(instrument)
        if current_price is None:
            logger.warning("[%s] No price for %s — skipping exit check", sim.sim_id, instrument)
            return False

        # Update MAE/MFE
        sim.update_excursion(trade_id, current_price)

        # Calculate current P&L percent (relative to entry)
        if entry_price <= 0:
            return False

        if direction == "LONG":
            current_pnl_pct = (current_price - entry_price) / entry_price
        else:
            current_pnl_pct = (entry_price - current_price) / entry_price

        # Read exit parameters from sim config (with global fallback)
        stop_loss_pct = sim._cfg("stop_loss_pct", 0.015)
        profit_target_pct = sim._cfg("profit_target_pct", 0.03)
        trailing_activate_pct = sim._cfg("trailing_stop_activate_pct", 0.015)
        trailing_trail_pct = sim._cfg("trailing_stop_trail_pct", 0.005)
        hold_max_sec = sim._cfg("hold_max_seconds", 21600)

        exit_reason: str | None = None
        exit_price = current_price

        # ── TP level tracking (price-based) ───────────────────────
        tp1 = trade.get("tp1_price")
        tp2 = trade.get("tp2_price")
        tp3 = trade.get("tp3_price")
        now_iso = datetime.now(ET).isoformat()

        if tp1 is not None and not trade.get("tp1_hit"):
            tp1_hit = (
                (direction == "LONG" and current_price >= tp1)
                or (direction == "SHORT" and current_price <= tp1)
            )
            if tp1_hit:
                trade["tp1_hit"] = now_iso
                trade["breakeven_stop"] = True
                trade["trailing_active"] = True  # Start trailing from TP1
                trade["stop_price"] = entry_price  # Initial floor = breakeven
                logger.info(
                    "[%s] TP1 hit at %.2f — stop to breakeven (%.2f), trailing activated",
                    trade_id, current_price, entry_price,
                )
                sim.save()

        if tp2 is not None and trade.get("tp1_hit") and not trade.get("tp2_hit"):
            tp2_hit = (
                (direction == "LONG" and current_price >= tp2)
                or (direction == "SHORT" and current_price <= tp2)
            )
            if tp2_hit:
                trade["tp2_hit"] = now_iso
                logger.info(
                    "[%s] TP2 hit at %.2f — trailing continues (stop at %.2f)",
                    trade_id, current_price, trade.get("stop_price", 0),
                )
                sim.save()

        # ── Trailing stop (activated at TP1, trails 1R behind price) ─
        # Once TP1 is hit, the stop ratchets up/down 1R behind the
        # current price.  It can only move in the trade's favour.
        if trade.get("trailing_active"):
            risk_points = abs(entry_price - (tp1 or entry_price))  # 1R distance
            if risk_points > 0:
                if direction == "LONG":
                    new_trail_stop = current_price - risk_points
                    if new_trail_stop > trade.get("stop_price", 0):
                        trade["stop_price"] = round(new_trail_stop, 4)
                        logger.debug(
                            "[%s] Trail raised to %.2f (price %.2f)",
                            trade_id, new_trail_stop, current_price,
                        )
                else:  # SHORT
                    new_trail_stop = current_price + risk_points
                    if new_trail_stop < trade.get("stop_price", float("inf")):
                        trade["stop_price"] = round(new_trail_stop, 4)
                        logger.debug(
                            "[%s] Trail lowered to %.2f (price %.2f)",
                            trade_id, new_trail_stop, current_price,
                        )

        # ── Time-based stop tightening ────────────────────────────
        # If 30+ min without TP1, tighten stop to 0.5R from entry
        # Cuts dead trades that chop around entry — the #1 P&L drain
        entry_time_str = trade.get("entry_time", "")
        if entry_time_str and not trade.get("tp1_hit") and not trade.get("_stop_tightened"):
            try:
                entry_dt = datetime.fromisoformat(entry_time_str)
                elapsed_min = (datetime.now(ET) - entry_dt).total_seconds() / 60
                if elapsed_min >= 30:
                    stop_dist = abs(entry_price - trade.get("stop_price", entry_price))
                    if stop_dist > 0:
                        tight_stop = (
                            entry_price - 0.5 * stop_dist if direction == "LONG"
                            else entry_price + 0.5 * stop_dist
                        )
                        trade["stop_price"] = tight_stop
                        trade["_stop_tightened"] = True
                        logger.info(
                            "[%s] 30min no TP1 — stop tightened to 0.5R (%.2f)",
                            trade_id, tight_stop,
                        )
                        sim.save()
            except Exception:
                pass

        # ── Priority 0: underwater exit (DISABLED by default) ─────
        # Force-exit a still-underwater, pre-TP1 trade after UNDERWATER_EXIT_MIN
        # minutes. Gated OFF (UNDERWATER_EXIT_MIN=0) because a walk-forward sweep
        # proved it destroys edge — see the constant at the top of this module.
        if (
            UNDERWATER_EXIT_MIN > 0
            and not trade.get("tp1_hit")
            and not trade.get("_underwater_checked")
            and entry_time_str
        ):
            try:
                entry_dt_uw = datetime.fromisoformat(entry_time_str)
                elapsed_min_uw = (datetime.now(ET) - entry_dt_uw).total_seconds() / 60
                if elapsed_min_uw >= UNDERWATER_EXIT_MIN:
                    is_underwater = (
                        (direction == "LONG" and current_price < entry_price)
                        or (direction == "SHORT" and current_price > entry_price)
                    )
                    if is_underwater:
                        exit_reason = "underwater_15min"
                        exit_price = current_price
                        logger.info(
                            "[%s] 15min underwater exit at %.2f (entry %.2f, P&L negative)",
                            trade_id, current_price, entry_price,
                        )
                    else:
                        # Price is still at or above water after 15 min — mark checked
                        # so we don't re-evaluate every tick
                        trade["_underwater_checked"] = True
                        sim.save()
            except Exception:
                pass

        # ── Priority 1: Price-based stop (signal's stop_price) ────────
        # This is the PRIMARY stop — uses the actual stop price from the signal.
        # After TP1: stop moves to breakeven (entry).
        # After TP2: trailing activated — stop trails 1R behind price.
        # The pct-based stop (1.5%) is only a fallback safety net.
        signal_stop = trade.get("stop_price")
        if exit_reason is None and signal_stop is not None:
            if direction == "LONG" and current_price <= signal_stop:
                if trade.get("trailing_active"):
                    exit_reason = "trailing_stop"
                    exit_price = _stop_fill_price(signal_stop, current_price, "LONG")
                elif trade.get("breakeven_stop"):
                    exit_reason = "breakeven_stop"
                    exit_price = _stop_fill_price(signal_stop, current_price, "LONG")
                else:
                    exit_reason = "stop_loss"
                    # at the stop, worsened by BOUNDED slippage — never the gapped price
                    exit_price = _stop_fill_price(signal_stop, current_price, "LONG")
            elif direction == "SHORT" and current_price >= signal_stop:
                if trade.get("trailing_active"):
                    exit_reason = "trailing_stop"
                    exit_price = _stop_fill_price(signal_stop, current_price, "SHORT")
                elif trade.get("breakeven_stop"):
                    exit_reason = "breakeven_stop"
                    exit_price = _stop_fill_price(signal_stop, current_price, "SHORT")
                else:
                    exit_reason = "stop_loss"
                    exit_price = _stop_fill_price(signal_stop, current_price, "SHORT")

        # Fallback: pct-based stop (safety net if signal stop somehow missed)
        if exit_reason is None and current_pnl_pct <= -stop_loss_pct:
            exit_reason = "stop_loss_pct"

        # ── Priority 2: Profit target (TP3 or pct-based) ─────────
        if exit_reason is None:
            if tp3 is not None:
                tp3_hit = (
                    (direction == "LONG" and current_price >= tp3)
                    or (direction == "SHORT" and current_price <= tp3)
                )
                if tp3_hit:
                    exit_reason = "profit_target_tp3"
            elif current_pnl_pct >= profit_target_pct:
                exit_reason = "profit_target"

        # ── Priority 3: Pct-based trailing stop (fallback) ─────────
        # Skipped when TP-based trailing is active (it handles stop movement)
        if exit_reason is None and not trade.get("trailing_active") and current_pnl_pct >= trailing_activate_pct:
            mfe_pct = trade.get("mfe_pct", 0.0)
            if mfe_pct > 0:
                # Calculate the trailing stop price
                if direction == "LONG":
                    trail_from = entry_price * (1 + mfe_pct)
                    trail_stop = trail_from * (1 - trailing_trail_pct)
                    if current_price <= trail_stop:
                        exit_reason = "trailing_stop"
                else:  # SHORT
                    trail_from = entry_price * (1 - mfe_pct)
                    trail_stop = trail_from * (1 + trailing_trail_pct)
                    if current_price >= trail_stop:
                        exit_reason = "trailing_stop"

        # ── Priority 4: Max hold time ────────────────────────────
        if exit_reason is None:
            entry_time_str = trade.get("entry_time", "")
            if entry_time_str:
                try:
                    entry_dt = datetime.fromisoformat(entry_time_str)
                    elapsed = (datetime.now(ET) - entry_dt).total_seconds()
                    if elapsed >= hold_max_sec:
                        exit_reason = "hold_max"
                except (ValueError, TypeError):
                    pass

        # ── Execute exit ─────────────────────────────────────────
        if exit_reason is not None:
            closed_trade = sim.record_close(trade_id, exit_price, exit_reason)
            if closed_trade:
                self._log_trade_close(sim.sim_id, closed_trade)
                return True

        # Save excursion updates even when no exit
        sim.save()
        return False

    # ── Analytics logging ──────────────────────────────────────────

    def _log_signal(
        self,
        sim_id: str,
        instrument: str,
        signal: Signal,
        outcome: str,
        block_reason: str,
    ) -> None:
        """Log a signal event to the analytics DB."""
        try:
            direction = signal.direction.value if hasattr(signal.direction, "value") else str(signal.direction)
            setup = signal.setup_type.value if hasattr(signal.setup_type, "value") else str(signal.setup_type)
            self.db.log_signal(
                sim_id=sim_id,
                instrument=instrument,
                signal_mode=setup,
                direction=direction,
                conviction=signal.conviction_score,
                entry_price=signal.entry_price,
                stop_price=signal.stop_price,
                target_price=signal.target_price,
                risk_reward=signal.risk_reward,
                outcome=outcome,
                block_reason=block_reason,
                session=signal.context.get("session", ""),
                regime=signal.context.get("regime", ""),
                metadata={
                    "notes": signal.notes,
                    "score_breakdown": signal.score_breakdown,
                },
            )
        except Exception:
            logger.exception("Failed to log signal to analytics DB")

    def _log_trade_close(self, sim_id: str, trade: dict[str, Any]) -> None:
        """Log a closed trade to the project_trades analytics table."""
        # ── Post-close cooldown reset ────────────────────────────────
        # Without this, _last_signal still carries the entry-time stamp
        # and the same setup can fire ~1 minute after exit (entry+16 min
        # already exceeds the 15-min signal_cooldown). Reset the timer to
        # exit time so the 15-min clock restarts from the close. For loss
        # exits, push the timestamp into the future by cooldown_after_stop_seconds
        # to add an extra "post-stop reflection" pause before the same
        # setup can re-enter.
        try:
            trade_inst_raw = trade.get("instrument", "")
            trade_det = SIM_TO_DETECTOR.get(trade_inst_raw, trade_inst_raw)
            close_dedup_key = f"{trade_det}:{trade.get('signal_mode', '')}:{trade.get('direction', '')}"
            close_lockout = time.monotonic()
            if trade.get("exit_reason") in (
                "stop_loss", "stop_loss_pct", "underwater_15min",
                "drawdown_breach", "account_blow",
            ):
                close_lockout += float(self._global.get("cooldown_after_stop_seconds", 300))
            self._last_signal.setdefault(sim_id, {})[close_dedup_key] = close_lockout
        except Exception:
            logger.debug("post-close cooldown reset failed", exc_info=True)

        try:
            self.db.ingest_project_data(
                project="futures-sim",
                payload={
                    "trades": [
                        {
                            "timestamp": trade.get("exit_time", now_et_iso()),
                            "instrument": trade.get("instrument", ""),
                            "direction": trade.get("direction", ""),
                            "side": trade.get("direction", ""),
                            "size": trade.get("qty", 0),
                            "entry_price": trade.get("entry_price", 0),
                            "exit_price": trade.get("exit_price", 0),
                            "pnl": trade.get("realized_pnl_dollars", 0),
                            "pnl_pct": trade.get("realized_pnl_pct", 0),
                            "status": "closed",
                            "strategy": trade.get("signal_mode", ""),
                            "sim_id": sim_id,
                            "metadata": {
                                "exit_reason": trade.get("exit_reason", ""),
                                "conviction": trade.get("conviction_score", 0),
                                "mae_pct": trade.get("mae_pct", 0),
                                "mfe_pct": trade.get("mfe_pct", 0),
                            },
                        }
                    ],
                },
            )
        except Exception:
            logger.exception("Failed to log trade close to analytics DB")

        # Discord + AI on trade exit
        pnl = trade.get("realized_pnl_dollars", 0)
        won = pnl > 0
        sim = self.sims.get(sim_id)
        streak = sim.consecutive_losses if sim else 0

        # Calculate REAL daily P&L across all sims (not just daily_loss)
        from datetime import datetime
        from zoneinfo import ZoneInfo
        today_str = datetime.now(ZoneInfo("US/Eastern")).strftime("%Y-%m-%d")
        daily_pnl = 0.0
        for s in self.sims.values():
            for t in s.trade_log:
                if t.get("exit_time", "").startswith(today_str):
                    daily_pnl += t.get("realized_pnl_dollars", 0)

        # Count wins/losses today
        wins_today = sum(
            1 for s in self.sims.values()
            for t in s.trade_log
            if t.get("exit_time", "").startswith(today_str) and t.get("realized_pnl_dollars", 0) > 0
        )
        losses_today = sum(
            1 for s in self.sims.values()
            for t in s.trade_log
            if t.get("exit_time", "").startswith(today_str) and t.get("realized_pnl_dollars", 0) < 0
        )

        try:
            from src.ai.discord import send_trade_result, send_streak_alert
            send_trade_result(
                instrument=trade.get("instrument", ""),
                direction=trade.get("direction", ""),
                pnl=pnl, won=won,
                setup=trade.get("signal_mode", ""),
                daily_pnl=daily_pnl, streak=streak,
                entry_price=trade.get("entry_price", 0),
                exit_price=trade.get("exit_price", 0),
                entry_time=trade.get("entry_time", ""),
                exit_time=trade.get("exit_time", ""),
                stop_price=trade.get("stop_price", 0),
                tp1_hit=trade.get("tp1_hit"),
                tp2_hit=trade.get("tp2_hit"),
                breakeven_stop=trade.get("breakeven_stop", False),
                risk_reward=trade.get("risk_reward", 0),
                wins_today=wins_today,
                losses_today=losses_today,
                exit_reason=trade.get("exit_reason", ""),
            )
            if streak >= 3:
                send_streak_alert(streak, daily_pnl)
        except Exception:
            pass

        # AI — once per trade, never double-call
        trade_id = trade.get("trade_id", "")
        if trade_id and trade_id not in self._ai_called_trades:
            self._ai_called_trades.add(trade_id)
            inst = trade.get("instrument", "")
            det_inst = SIM_TO_DETECTOR.get(inst, inst)
            try:
                if not won:
                    # Loss coach — calming message with system stats
                    from src.ai.explainer import coach_after_loss
                    coach_text = coach_after_loss(
                        loss_amount=pnl, streak_length=streak,
                        daily_pnl=daily_pnl,
                    )
                    if coach_text:
                        self.last_ai_explanations[f"{det_inst}_coach"] = coach_text
                else:
                    # Brief win explanation
                    self.last_ai_explanations[f"{det_inst}_result"] = (
                        f"Winner! +${pnl:.0f} on {trade.get('direction', '')} "
                        f"{inst} ({trade.get('signal_mode', '')}). "
                        f"Today's P&L: ${daily_pnl:.0f}."
                    )
            except Exception:
                pass

    # ── Snapshot / summary ─────────────────────────────────────────

    def snapshot_all(self) -> None:
        """Write a balance snapshot for every sim to the analytics DB."""
        for sim_id, sim in self.sims.items():
            try:
                self.db.log_sim_snapshot(sim_id, sim.summary())
            except Exception:
                logger.exception("Failed to snapshot sim %s", sim_id)

    def get_all_summaries(self) -> list[dict[str, Any]]:
        """Return summary dicts for all sims (for dashboard consumption)."""
        return [sim.summary() for sim in self.sims.values()]

    def get_sim(self, sim_id: str) -> SimPortfolio | None:
        """Look up a sim by ID."""
        return self.sims.get(sim_id)

    def get_instrument_states(self) -> list[dict[str, Any]]:
        """Return per-instrument states for the dashboard (ES, NQ, GC)."""
        from simulation.instrument_status import get_instrument_states
        from simulation.sim_signals import get_brain_decisions
        return get_instrument_states(
            sims=self.sims,
            signals_by_inst=self.last_signals_by_inst,
            brain_decisions=get_brain_decisions(),
        )
