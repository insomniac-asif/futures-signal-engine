"""SimWatcher — async background loops that drive the sim system.

Runs entry scanning, exit monitoring, heartbeat writing, and periodic
snapshots as concurrent asyncio tasks. Similar to QQQBot's watcher pattern.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from zoneinfo import ZoneInfo

from core.market_clock import is_eth, is_rth, now_et
from core.runtime_state import RUNTIME
from simulation.sim_engine import SimEngine

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HEARTBEAT_PATH = PROJECT_ROOT / "data" / "heartbeat.json"

# Loop intervals (seconds)
ENTRY_INTERVAL = 60
EXIT_INTERVAL = 5   # Was 30. Reduced after the 2026-04-16 $8K blow where
                     # the exit loop was starved for 9 min by CPU-bound
                     # enrichment blocking the asyncio event loop.
HEARTBEAT_INTERVAL = 60
SNAPSHOT_INTERVAL = 300  # 5 minutes
NARRATIVE_INTERVAL = 300  # 5 minutes


class SimWatcher:
    """Runs concurrent loops for entry scanning, exit monitoring, and housekeeping."""

    def __init__(self, engine: SimEngine) -> None:
        self.engine = engine
        self._running = False
        self._start_time: float = 0.0
        self._loop_counts: dict[str, int] = {
            "entry": 0,
            "exit": 0,
            "heartbeat": 0,
            "snapshot": 0,
        }
        self._last_narrative_time: float = 0.0
        self._eod_review_done_today: bool = False

        # OHLC Logger — TheBrain's memory
        from core.ohlc_logger import OHLCLogger
        self._ohlc = OHLCLogger()

    # ── Lifecycle ──────────────────────────────────────────────────

    async def start(self) -> None:
        """Start all background loops. Blocks until stop() is called."""
        self._running = True
        self._start_time = time.monotonic()
        logger.info("SimWatcher starting — entry=%ds, exit=%ds, hb=%ds, snap=%ds",
                     ENTRY_INTERVAL, EXIT_INTERVAL, HEARTBEAT_INTERVAL, SNAPSHOT_INTERVAL)

        await asyncio.gather(
            self._entry_loop(),
            self._exit_loop(),
            self._heartbeat_loop(),
            self._snapshot_loop(),
            return_exceptions=True,
        )

    def stop(self) -> None:
        """Signal all loops to stop after their current iteration."""
        self._running = False
        logger.info("SimWatcher stop requested")

    @property
    def uptime_seconds(self) -> float:
        if self._start_time == 0.0:
            return 0.0
        return time.monotonic() - self._start_time

    # ── Entry loop ─────────────────────────────────────────────────

    async def _entry_loop(self) -> None:
        """Every 60 seconds, scan for entry signals on session-active instruments.

        Session filtering is handled per-instrument inside SimEngine.check_entries(),
        so the watcher no longer gates on a single is_rth() check.

        SAFETY (2026-04-16): check_entries includes the enrichment pipeline which
        is CPU-bound and blocks the asyncio event loop. To prevent the exit loop
        from being starved (which caused a -$8K blow when stops couldn't fire for
        9 minutes), we:
          1. Run a pre-scan exit check synchronously BEFORE the heavy scan.
          2. Run check_entries in a thread pool so the event loop stays free.
        """
        while self._running:
            try:
                # SAFETY: always check exits BEFORE the heavy enrichment scan.
                # This is a belt — the exit loop is the primary check, but if
                # enrichment blocks for minutes, this guarantees at least one
                # exit check per 60s entry cycle.
                if RUNTIME.can_exit:
                    try:
                        pre_exits = self.engine.check_exits()
                        if pre_exits:
                            logger.info("Pre-scan exit check: %d trades closed", pre_exits)
                    except Exception:
                        logger.debug("Pre-scan exit check failed", exc_info=True)

                if RUNTIME.can_enter:
                    # Run the heavy scan (enrichment + brain scoring) in the
                    # default thread pool so the asyncio event loop stays free
                    # for the 5-second exit loop to fire on schedule.
                    entries = await asyncio.to_thread(self.engine.check_entries)
                    if entries:
                        logger.info("Entry loop: %d new trades", entries)
                    self._loop_counts["entry"] += 1

                # Log market data to TheBrain's memory
                try:
                    from core.data_service import get_latest_price, get_price_source
                    for inst in ["ES", "NQ", "GC"]:
                        price = get_latest_price(inst)
                        if price:
                            self._ohlc.log_price(inst, price, get_price_source(inst))
                except Exception:
                    pass

                # Write instrument states for dashboard
                self._write_instrument_states()

                # Auto-narrator (every 5 minutes during active sessions)
                if is_eth() and (time.time() - self._last_narrative_time) > NARRATIVE_INTERVAL:
                    try:
                        from src.ai.narrator import generate_narrative
                        from core.data_service import get_latest_price
                        from core.market_clock import classify_session

                        prices = {inst: get_latest_price(inst) for inst in ["ES", "NQ", "GC"]}
                        states = self.engine.get_instrument_states()
                        regimes = {}
                        for inst_data in states:
                            regimes[inst_data.get("instrument", "")] = inst_data.get("regime", "UNKNOWN")

                        narrative = generate_narrative(
                            prices=prices, regimes=regimes, session=classify_session(),
                        )
                        if narrative:
                            self._last_narrative_time = time.time()
                            self.engine.last_ai_explanations["narrator"] = narrative
                            logger.info("AI narrative updated: %s", narrative[:80])
                    except Exception:
                        logger.debug("Auto-narrative failed", exc_info=True)

                # EOD review (once after 17:15 ET)
                from datetime import time as dtime
                now_time = now_et().time()
                if dtime(17, 15) <= now_time <= dtime(17, 30) and not self._eod_review_done_today:
                    try:
                        from src.ai.explainer import generate_eod_summary

                        # Get today's stats
                        trades_today = 0
                        wins_today = 0
                        net_pnl = 0.0
                        for sim_id, sim in self.engine.sims.items():
                            for trade in sim.trade_log:
                                if trade.get("exit_time", "").startswith(now_et().strftime("%Y-%m-%d")):
                                    trades_today += 1
                                    pnl = trade.get("realized_pnl_dollars", 0)
                                    net_pnl += pnl
                                    if pnl > 0:
                                        wins_today += 1

                        if trades_today > 0:
                            review = generate_eod_summary(
                                date=now_et().strftime("%Y-%m-%d"),
                                trades=trades_today,
                                wins=wins_today,
                                losses=trades_today - wins_today,
                                net_pnl=net_pnl,
                            )
                            if review:
                                self.engine.last_ai_explanations["eod_review"] = review
                                report_dir = PROJECT_ROOT / "reports" / "daily"
                                report_dir.mkdir(parents=True, exist_ok=True)
                                report_path = report_dir / f"{now_et().strftime('%Y-%m-%d')}_review.txt"
                                report_path.write_text(review)
                                logger.info("EOD review generated: %s", review[:80])

                            # Discord daily summary
                            try:
                                from src.ai.discord import send_daily_summary
                                from src.risk.drawdown_manager import DrawdownManager
                                dd = DrawdownManager()
                                blow_stats = dd.get_blow_stats()

                                # Find best/worst trades
                                day_trades = []
                                today_str = now_et().strftime("%Y-%m-%d")
                                for s in self.engine.sims.values():
                                    for t in s.trade_log:
                                        if t.get("exit_time", "").startswith(today_str):
                                            day_trades.append(t)
                                best = max(day_trades, key=lambda t: t.get("realized_pnl_dollars", 0)) if day_trades else None
                                worst = min(day_trades, key=lambda t: t.get("realized_pnl_dollars", 0)) if day_trades else None

                                send_daily_summary(
                                    date=today_str,
                                    trades=trades_today,
                                    wins=wins_today,
                                    losses=trades_today - wins_today,
                                    net_pnl=net_pnl,
                                    drawdown_status=dd.check_drawdown().status.value,
                                    days_since_blow=blow_stats.get("days_since_last_blow", 0),
                                    blow_count=blow_stats.get("total_blows", 0),
                                    best_trade={"instrument": best.get("instrument", ""), "pnl": best.get("realized_pnl_dollars", 0)} if best else None,
                                    worst_trade={"instrument": worst.get("instrument", ""), "pnl": worst.get("realized_pnl_dollars", 0)} if worst else None,
                                    ai_summary=review[:300] if review else "",
                                )
                            except Exception:
                                logger.debug("Discord daily summary failed", exc_info=True)

                        self._eod_review_done_today = True
                    except Exception:
                        logger.debug("EOD review failed", exc_info=True)

                # Reset EOD flag at midnight
                if now_time < dtime(0, 5):
                    self._eod_review_done_today = False

            except Exception:
                logger.exception("Entry loop error")

            # Memory optimization: collect garbage after each scan cycle
            gc.collect()

            # Log memory usage every 10 cycles (~10 min)
            if self._loop_counts.get("entry", 0) % 10 == 0:
                try:
                    # RSS from /proc/self/status (Linux)
                    pid = os.getpid()
                    with open(f"/proc/{pid}/status") as f:
                        for line in f:
                            if line.startswith("VmRSS:"):
                                rss_kb = int(line.split()[1])
                                logger.info(
                                    "Memory: RSS=%dMB | gc objects=%d",
                                    rss_kb // 1024, len(gc.get_objects()),
                                )
                                break
                except Exception:
                    pass  # Non-Linux or /proc not available

            await asyncio.sleep(ENTRY_INTERVAL)

    # ── Exit loop ──────────────────────────────────────────────────

    async def _exit_loop(self) -> None:
        """Every 30 seconds, check open trades for exits."""
        while self._running:
            try:
                if RUNTIME.can_exit:
                    exits = self.engine.check_exits()
                    if exits:
                        logger.info("Exit loop: %d trades closed", exits)
                    self._loop_counts["exit"] += 1
            except Exception:
                logger.exception("Exit loop error")
            await asyncio.sleep(EXIT_INTERVAL)

    # ── Heartbeat loop ─────────────────────────────────────────────

    async def _heartbeat_loop(self) -> None:
        """Every 60 seconds, write heartbeat file and DB record."""
        while self._running:
            try:
                self._write_heartbeat()
                self._loop_counts["heartbeat"] += 1
            except Exception:
                logger.exception("Heartbeat loop error")
            await asyncio.sleep(HEARTBEAT_INTERVAL)

    def _write_instrument_states(self) -> None:
        """Write per-instrument states + TheBrain status to JSON for the dashboard."""
        try:
            from simulation.sim_signals import get_brain_status, get_brain_decisions, get_brain_analysis, get_enrichment_cache

            states = self.engine.get_instrument_states()
            brain_status = get_brain_status()
            brain_decisions_raw = get_brain_decisions()
            now_iso = datetime.now(ET).isoformat()

            # Get cached brain analysis for watching narratives
            brain_analysis_data = {}
            try:
                brain_analysis_raw = get_brain_analysis()
                for inst, a in brain_analysis_raw.items():
                    from src.signals.brain_analysis import BrainAnalysis
                    brain_analysis_data[inst] = {
                        "narrative": BrainAnalysis().generate_watching_narrative(inst, a),
                        "bias": a.get("bias"),
                        "trend": a.get("trend"),
                        "expectation": a.get("expectation"),
                        "aggression": a.get("aggression"),
                        "arrival_minutes": a.get("arrival_minutes"),
                    }
            except Exception:
                logger.debug("Brain analysis for dashboard failed", exc_info=True)

            # Enabled strategy modes from active sims. A wildcard sim
            # (signal_mode ANY/*) is recorded separately so every real
            # setup registers as having an active sim downstream.
            active_modes = set()
            wildcard_sim_alive = False
            for sim_id, sim in self.engine.sims.items():
                if sim.is_dead:
                    continue
                mode = sim.profile.get("signal_mode", "")
                if mode in ("ANY", "*", ""):
                    wildcard_sim_alive = True
                else:
                    active_modes.add(mode)

            # Serialize brain decisions
            from src.signals.models import compute_entry_zone
            brain_decisions = []
            for d in brain_decisions_raw[:15]:  # top 15
                d_setup = d.signal.setup_type.value if hasattr(d.signal.setup_type, "value") else str(d.signal.setup_type)

                # Entry zone: is this signal still tradeable at current price?
                try:
                    from core.data_service import get_latest_price as _glp
                    cur_price = _glp(d.signal.instrument)
                except Exception:
                    cur_price = None
                entry_zone = compute_entry_zone(d.signal, cur_price)

                brain_decisions.append({
                    "instrument": d.signal.instrument,
                    "setup": d_setup,
                    "has_active_sim": wildcard_sim_alive or (d_setup in active_modes),
                    "direction": d.signal.direction.value if hasattr(d.signal.direction, "value") else str(d.signal.direction),
                    "confidence": d.confidence,
                    "tier": d.tier,
                    "tier_label": d.tier_label,
                    "hard_blocked": d.hard_blocked,
                    "hard_block_reason": d.hard_block_reason,
                    "reasons_for": d.reasons_for,
                    "reasons_against": d.reasons_against,
                    "explanation": d.explanation,
                    "action": d.action,
                    "entry_price": d.signal.entry_price,
                    "stop_price": d.signal.stop_price,
                    "target_price": d.signal.target_price,
                    "tp1_price": d.signal.tp1_price,
                    "tp2_price": d.signal.tp2_price,
                    "tp3_price": d.signal.tp3_price,
                    "risk_reward": d.signal.risk_reward,
                    "conviction_score": d.signal.conviction_score,
                    "notes": d.signal.notes,
                    "context_summary": getattr(d, "context_summary", ""),
                    "entry_zone": entry_zone,
                    "factors": [
                        {"name": f.name, "weight": f.weight, "points": f.points,
                         "is_for": f.is_for, "reason": f.reason}
                        for f in d.factors
                    ],
                })

            # Include eval config so dashboard can show the banner
            eval_config = {}
            try:
                from src.signals.eval_filter import get_eval_filter
                ef = get_eval_filter()
                eval_config = {
                    "enabled": ef.enabled,
                    "banner": ef.banner_text(),
                    "strategies": sorted(ef.strategy_names),
                    "combo_count": ef.combo_count,
                    "daily_loss_cap": ef.daily_loss_cap,
                    "ruin_probability": ef.ruin_probability,
                }
            except Exception:
                logger.debug("Eval config injection failed", exc_info=True)

            # Drawdown state for dashboard banner — EOD-TRAILING model, same as the
            # engine's breach gate + /api/drawdown (single source of truth:
            # trailing_tracker_from_eod). The OLD block here fed DrawdownManager only
            # TODAY's P&L, so with no trades today it wrote realized=0/equity=50000
            # forever while the sims held the real cumulative P&L — the "$0 drawdown"
            # bug. Now: cumulative truth + the trailing floor/HWM risk view.
            drawdown_data = {}
            try:
                from src.risk.drawdown_manager import DrawdownManager
                from src.risk.drawdown import trailing_tracker_from_eod
                dd = DrawdownManager()
                today_str = now_iso[:10]
                daily_pnl = 0.0
                by_day: dict[str, float] = {}
                start_total = 0.0
                cur_balance = 0.0
                sims = getattr(self.engine, "sims", None) or {}
                if sims:
                    # live engine state (authoritative in-process)
                    for sim in sims.values():
                        start_total += getattr(sim, "balance_start", 50000)
                        cur_balance += getattr(sim, "balance", 0) or 0
                        for t in sim.trade_log:
                            et_ = t.get("exit_time", "")
                            pnl_ = t.get("realized_pnl_dollars", 0) or 0
                            if et_.startswith(today_str):
                                daily_pnl += pnl_
                            if et_[:10]:
                                by_day[et_[:10]] = by_day.get(et_[:10], 0.0) + pnl_
                else:
                    # fallback: rebuild from the persisted sim files
                    import json as _jj
                    for path in (PROJECT_ROOT / "data" / "sims").glob("SIM*.json"):
                        try:
                            sim_data = _jj.loads(path.read_text())
                            start_total += sim_data.get("balance_start", 50000) or 50000
                            cur_balance += sim_data.get("balance", 0) or 0
                            for t in sim_data.get("trade_log", []):
                                et_ = t.get("exit_time", "")
                                pnl_ = t.get("realized_pnl_dollars", 0) or 0
                                if et_.startswith(today_str):
                                    daily_pnl += pnl_
                                if et_[:10]:
                                    by_day[et_[:10]] = by_day.get(et_[:10], 0.0) + pnl_
                        except Exception:
                            pass
                if start_total <= 0:
                    start_total = 50000.0
                # POST-BLOW RE-BASELINE (Asif's rule): after a blow the trail restarts
                # from baseline; pre-blow history lives in data/postmortems/.
                from src.risk.drawdown import apply_blow_rebaseline
                by_day, start_total, blow_d = apply_blow_rebaseline(by_day, start_total)
                total_realized = round(sum(by_day.values()), 2)
                # epoch equity (== balances when no blow; re-baselined after one)
                cur_balance = start_total + total_realized
                # epoch truth into the manager (keeps blow-history fields honest)
                dd.set_realized(total_realized)
                drawdown_data = dd.to_dict()
                # trailing-risk truth overlaid (floor ratchets up on EOD highs)
                tracker = trailing_tracker_from_eod(by_day, start_total, 2000.0,
                                                    before_date=today_str)
                state = tracker.check_intraday(cur_balance)
                drawdown_data.update({
                    "model": "EOD-trailing (Lucid): floor ratchets up on end-of-day highs",
                    "status": state.status.value,
                    "equity": round(cur_balance, 2),
                    "realized_pnl": total_realized,
                    "today_realized": round(daily_pnl, 2),
                    "high_water_mark": round(state.high_water_mark, 2),
                    "drawdown_floor": round(state.drawdown_floor, 2),
                    "cushion_to_floor": round(cur_balance - state.drawdown_floor, 2),
                    "rebaselined_after_blow": blow_d,   # None = never blown
                })
            except Exception:
                logger.debug("Drawdown data for instrument_states failed", exc_info=True)

            # Enrichment cache (RVOL, CVD, killzone, volume profile, etc.)
            enrichment_data = {}
            try:
                enrichment_data = get_enrichment_cache()
            except Exception:
                logger.debug("Enrichment cache read failed", exc_info=True)

            # Surface global entry-block reason so the dashboard can
            # downgrade TRADE_NOW cards to "SIGNAL ONLY" with the reason.
            entry_block = None
            try:
                entry_block = self.engine.get_entry_block_reason()
            except Exception:
                logger.debug("get_entry_block_reason failed", exc_info=True)

            output = {
                "instruments": states,
                "brain": brain_status or {},
                "brain_decisions": brain_decisions,
                "brain_analysis": brain_analysis_data,
                "enrichment": enrichment_data,
                "eval_config": eval_config,
                "drawdown": drawdown_data,
                "entry_blocked": entry_block,
                "generated_at": now_iso,
                "ai_explanations": dict(self.engine.last_ai_explanations),
            }

            states_path = PROJECT_ROOT / "data" / "instrument_states.json"
            states_path.parent.mkdir(parents=True, exist_ok=True)
            states_path.write_text(json.dumps(output, indent=2, default=str))
        except Exception:
            logger.exception("Failed to write instrument states")

    def _write_heartbeat(self) -> None:
        """Write heartbeat JSON to disk and analytics DB."""
        now = datetime.now(ET)
        open_count = sum(len(s.open_trades) for s in self.engine.sims.values())
        alive_count = sum(1 for s in self.engine.sims.values() if not s.is_dead)

        hb: dict[str, Any] = {
            "timestamp": now.isoformat(),
            "state": RUNTIME.state.value,
            "kill_switch": RUNTIME.kill_switch,
            "uptime_seconds": round(self.uptime_seconds, 1),
            "sims_total": len(self.engine.sims),
            "sims_alive": alive_count,
            "open_trades": open_count,
            "loop_counts": dict(self._loop_counts),
            "is_rth": is_rth(),
        }

        # Write to file
        HEARTBEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
        HEARTBEAT_PATH.write_text(json.dumps(hb, indent=2))

        # Write to analytics DB
        try:
            self.engine.db.ingest_project_data(
                project="futures-sim",
                payload={
                    "heartbeat": {
                        "timestamp": now.isoformat(),
                        "status": RUNTIME.state.value,
                        "version": "1.0.0",
                        "uptime_seconds": self.uptime_seconds,
                        "metadata": {
                            "sims_alive": alive_count,
                            "open_trades": open_count,
                        },
                    }
                },
            )
        except Exception:
            logger.exception("Failed to write heartbeat to DB")

    # ── Snapshot loop ──────────────────────────────────────────────

    async def _snapshot_loop(self) -> None:
        """Every 5 minutes, snapshot all sim balances to analytics DB."""
        while self._running:
            try:
                self.engine.snapshot_all()
                self._write_portfolio_snapshot()
                self._loop_counts["snapshot"] += 1
            except Exception:
                logger.exception("Snapshot loop error")

            # Log 5m bars to memory
            try:
                from core.data_service import fetch_live_bars
                for inst in ["ES", "NQ", "GC"]:
                    df = fetch_live_bars(inst, interval="5m", period="1d")
                    if not df.empty:
                        # Only log the last 3 bars (to avoid re-logging everything)
                        for ts, row in df.tail(3).iterrows():
                            self._ohlc.log_bar(
                                inst, "5m", ts.isoformat(),
                                float(row["open"]), float(row["high"]),
                                float(row["low"]), float(row["close"]),
                                float(row.get("volume", 0))
                            )
            except Exception:
                logger.debug("Bar logging failed", exc_info=True)

            # Cleanup old ticks (keep 24 hours)
            try:
                self._ohlc.cleanup_old_ticks(24)
            except Exception:
                pass

            await asyncio.sleep(SNAPSHOT_INTERVAL)

    def _write_portfolio_snapshot(self) -> None:
        """Write an aggregate portfolio snapshot to the projects table."""
        summaries = self.engine.get_all_summaries()
        if not summaries:
            return

        total_balance = sum(s["balance"] for s in summaries)
        total_pnl = sum(s["pnl"] for s in summaries)
        total_trades = sum(s["total_trades"] for s in summaries)
        total_open = sum(s["open_trades"] for s in summaries)

        # Aggregate win rate (weighted by trade count)
        weighted_wr = 0.0
        total_t = 0
        for s in summaries:
            if s["total_trades"] > 0:
                weighted_wr += s["win_rate"] * s["total_trades"]
                total_t += s["total_trades"]
        avg_win_rate = weighted_wr / total_t if total_t > 0 else 0.0

        try:
            self.engine.db.ingest_project_data(
                project="futures-sim",
                payload={
                    "snapshot": {
                        "timestamp": datetime.now(ET).isoformat(),
                        "daily_pnl": sum(s.get("daily_loss", 0) * -1 for s in summaries),
                        "cumulative_pnl": total_pnl,
                        "win_rate": round(avg_win_rate, 4),
                        "total_trades": total_trades,
                        "open_positions": total_open,
                        "balance": total_balance,
                        "metadata": {
                            "sims_alive": sum(1 for s in summaries if not s["is_dead"]),
                            "sims_dead": sum(1 for s in summaries if s["is_dead"]),
                        },
                    }
                },
            )
        except Exception:
            logger.exception("Failed to write portfolio snapshot")
